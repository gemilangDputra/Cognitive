#pragma once

/**
 * @file optimizer/optimizer_base.hpp
 * @brief Shared part of every optimizer: parameter registry, config and zero_grad.
 *
 * A derived optimizer (CRTP) adds `step()` and whatever state it needs:
 *
 *     template<typename T>
 *     class sgd : public optimizer_base<sgd<T>, T, sgd_config<T>> { ... };
 *
 * The base stores non-owning pointers to the parameters. The parameters must outlive the optimizer.
 *
 * Save and load: `opt.save("adam")` writes `adam.copt` and `opt.load("adam")` reads it back into an
 * optimizer of the same kind that has the same parameters added in the same order. The file holds the
 * optimizer's name, its hyperparameters (learning rate, momentum, ...) and its state tensors, not
 * the parameters (see copt.hpp). A derived optimizer supports it by providing, besides `step()`:
 *
 *     static constexpr std::string_view kind = "sgd";                 // name written into the file
 *     template<class F> static void visit_config(Config&, F&&);       // f("learning_rate", cfg.learning_rate) ...
 *     std::vector<state_slot<T>> export_state(std::size_t k) const;   // the state tensors of parameter k
 *     void import_state(const Config&, std::vector<std::vector<state_slot<T>>>&, std::string_view source);
 *                                                                      // checks them, then replaces the state
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <spdlog/fmt/fmt.h>

#include <cognitive/log/report.hpp>           // log::raise

#include <cognitive/autograd/mode.hpp>
#include <cognitive/core/layout.hpp>
#include <cognitive/core/text.hpp>
#include <cognitive/io/codec.hpp>
#include <cognitive/io/load.hpp>
#include <cognitive/io/save.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/optimizer/copt.hpp>

namespace cognitive::learn::optimizer {
    /// One named state tensor of one parameter, such as the `m` of Adam. What is saved in a `.copt` file.
    template<typename T>
    struct state_slot {
        std::string name;
        tensor<T> value;
    };

    /**
     * @brief Common state and behavior of optimizers.
     * @tparam Derived the optimizer class itself (CRTP).
     * @tparam T       element type of the parameters.
     * @tparam Config  config type, must satisfy `optimizer_config_like`.
     */
    template<typename Derived, typename T, typename Config>
    class optimizer_base {
        public:
        /// Element type of the parameters (checked by `optimizer_like`).
        using value_type = T;
        /// Config type this optimizer is built from (checked by `optimizer_like`).
        using config_type = Config;

        /// @param config hyperparameters, copied.
        explicit optimizer_base(const Config& config) : config_(config) {
            const T lr = config.learning_rate;
            if (!(lr > T{0}) || !std::isfinite(lr)) log::raise<log::code::learning_rate_invalid>("optimizer", lr);
        }

        /**
         * @brief Registers a parameter to update.
         * @param param parameter tensor. The optimizer keeps a pointer, so it must outlive the optimizer.
         */
        void add_param(tensor<T>& param) {
            params_.push_back(&param);
        }

        /// Clears the gradient of every registered parameter.
        void zero_grad() {
            for (tensor<T>* p : params_) p->zero_grad();
        }

        /// The hyperparameters this optimizer was built with (or loaded).
        const Config& config() const noexcept { return config_; }

        // ---- save and load (the .copt format, see copt.hpp) -------------------------------------------------
        /// Writes the optimizer name, hyperparameters and state to a binary stream, as one record.
        void save(std::ostream& os) const { write_state(os, "the stream"); }

        /// Writes the optimizer name, hyperparameters and state to the file `file` (`".copt"` is added unless the name
        /// ends with it), replacing it. The parameters are not saved: they belong to the model.
        void save(const std::filesystem::path& file) const {
            const std::filesystem::path path = copt_path(file);
            const std::string name = path.string();
            std::ofstream os(path, std::ios::binary | std::ios::trunc);
            if (!os) log::raise<log::code::io_open>("optimizer::save()", name, "writing");
            write_state(os, name);
            os.close();
            if (!os) log::raise<log::code::io_write>("optimizer::save()", name);
        }

        /// Reads one record from a binary stream into this optimizer. See `load(file)`.
        void load(std::istream& is) { read_state(is, "the stream"); }

        /**
         * @brief Restores the hyperparameters and the state saved by `save`.
         *
         * Add the same parameters, in the same order, before loading: the state is matched to them by
         * position and checked against their shapes. The optimizer must be of the kind the file was saved
         * from (`std::invalid_argument` otherwise), with the same element type. The hyperparameters in
         * the file replace the ones the optimizer has. Nothing changes when the file does not fit; a
         * damaged or cut-short file raises `std::runtime_error`.
         */
        void load(const std::filesystem::path& file) {
            const std::filesystem::path path = copt_path(file);
            const std::string name = path.string();
            std::ifstream is(path, std::ios::binary);
            if (!is) log::raise<log::code::io_open>("optimizer::load()", name, "reading");
            read_state(is, name);
            if (is.peek() != std::ifstream::traits_type::eof()) {
                log::raise<log::code::io_corrupt>("optimizer::load()", name, "more data follows the optimizer state");
            }
        }

        protected:
        /// The slot `name` of `slots`, or null.
        static const tensor<T>* find_slot(const std::vector<state_slot<T>>& slots, std::string_view name) {
            for (const state_slot<T>& s : slots) {
                if (s.name == name) return &s.value;
            }
            return nullptr;
        }

        /// The slot `name` of `slots`. Call `expect_slots` first.
        static const tensor<T>& slot(const std::vector<state_slot<T>>& slots, std::string_view name) {
            return *find_slot(slots, name);
        }

        /// Checks that the slots of parameter `k` are exactly `names`, each once, in any order (`io_mismatch` otherwise).
        static void expect_slots(const std::vector<state_slot<T>>& slots, std::initializer_list<std::string_view> names,
                                 std::size_t k, std::string_view source) {
            bool ok = slots.size() == names.size();
            for (std::string_view n : names) ok = ok && find_slot(slots, n) != nullptr;
            if (ok) return;
            std::string expected;
            for (std::string_view n : names) expected += (expected.empty() ? "" : ", ") + std::string(n);
            std::string got;
            for (const state_slot<T>& s : slots) got += (got.empty() ? "" : ", ") + s.name;
            log::raise<log::code::io_mismatch>("optimizer::load()", source,
                                               fmt::format("parameter {} has the state [{}], but this optimizer keeps [{}]", k, got, expected));
        }

        /// Checks that the state tensor `name` of parameter `k` has `shape` (`io_mismatch` otherwise).
        static void expect_shape(const tensor<T>& value, const shape_t& shape, std::string_view name, std::size_t k,
                                 std::string_view source) {
            if (value.shape() == shape) return;
            log::raise<log::code::io_mismatch>("optimizer::load()", source,
                                               fmt::format("the state '{}' of parameter {} has shape {}, but the parameter has shape {}",
                                                           name, k, shape_text(value.shape()), shape_text(shape)));
        }

        /// Turns autograd off for its lifetime and restores the previous state.
        class no_grad_guard {
            public:
            no_grad_guard() : was_enabled_(autograd::is_grad_enabled()) { autograd::set_grad_enabled(false); }
            ~no_grad_guard() { autograd::set_grad_enabled(was_enabled_); }
            no_grad_guard(const no_grad_guard&) = delete;
            no_grad_guard& operator=(const no_grad_guard&) = delete;
            private:
            bool was_enabled_;
        };

        /// Hyperparameters, copied at construction.
        Config config_;
        /// Non-owning pointers to the registered parameters, in registration order.
        std::vector<tensor<T>*> params_;

        private:
        void write_state(std::ostream& os, std::string_view source) const {
            static_assert(io::serializable<T>, "save needs an element type with an io::codec (see cognitive/io/codec.hpp)");
            const Derived& self = static_cast<const Derived&>(*this);

            copt_info info;
            info.optimizer = std::string(Derived::kind);
            info.dtype = std::string(io::codec<T>::name);
            Config copy = config_;
            Derived::visit_config(copy, [&](std::string_view name, T& value) {
                info.hyperparameters.push_back(hyperparameter{std::string(name), static_cast<double>(value)});
            });
            info.parameters = params_.size();
            write_copt_header(os, info, source);

            for (std::size_t k = 0; k < params_.size(); ++k) {
                const std::vector<state_slot<T>> slots = self.export_state(k);
                write_piece(os, source, [&](io::writer& out) { out.put<std::uint32_t>(static_cast<std::uint32_t>(slots.size())); });
                for (const state_slot<T>& s : slots) {
                    write_piece(os, source, [&](io::writer& out) { out.string(s.name); });
                    io::write_tensor(os, s.value, source);
                }
            }
            if (!os) log::raise<log::code::io_write>("optimizer::save()", source);
        }

        void read_state(std::istream& is, std::string_view source) {
            static_assert(io::serializable<T>, "load needs an element type with an io::codec (see cognitive/io/codec.hpp)");
            constexpr std::string_view where = "optimizer::load()";
            Derived& self = static_cast<Derived&>(*this);

            const copt_info info = read_copt_header(is, source);
            if (info.optimizer != Derived::kind) log::raise<log::code::io_optimizer>(where, source, info.optimizer, Derived::kind);
            if (info.dtype != io::codec<T>::name) log::raise<log::code::io_dtype>(where, source, info.dtype, io::codec<T>::name);

            // The hyperparameters: exactly the ones this optimizer has.
            Config loaded = config_;
            std::size_t known = 0;
            std::string missing;
            Derived::visit_config(loaded, [&](std::string_view name, T& value) {
                ++known;
                for (const hyperparameter& h : info.hyperparameters) {
                    if (h.name != name) continue;
                    value = static_cast<T>(h.value);
                    if (!std::isfinite(value)) {
                        log::raise<log::code::io_corrupt>(where, source, fmt::format("the hyperparameter '{}' is not a finite number", name));
                    }
                    return;
                }
                missing += (missing.empty() ? "" : ", ") + std::string(name);
            });
            if (!missing.empty()) log::raise<log::code::io_mismatch>(where, source, fmt::format("it has no value for {}", missing));
            if (info.hyperparameters.size() != known) {
                log::raise<log::code::io_mismatch>(where, source, fmt::format("it holds {} hyperparameter(s), but a '{}' optimizer has {}",
                                                                              info.hyperparameters.size(), Derived::kind, known));
            }
            if (!(loaded.learning_rate > T{0})) log::raise<log::code::learning_rate_invalid>(where, loaded.learning_rate);

            if (info.parameters != params_.size()) {
                log::raise<log::code::io_mismatch>(where, source, fmt::format("it holds the state of {} parameter(s), but {} are added to the optimizer",
                                                                              info.parameters, params_.size()));
            }

            // The state of every parameter, kept aside until it has been checked.
            std::vector<std::vector<state_slot<T>>> staged(params_.size());
            for (std::size_t k = 0; k < params_.size(); ++k) {
                const std::size_t count = io::read_uint<std::uint32_t>(is, source);
                if (count > copt_max_fields) {
                    log::raise<log::code::io_corrupt>(where, source, fmt::format("parameter {} claims {} state tensors, more than the {} a file can hold", k, count, copt_max_fields));
                }
                for (std::size_t i = 0; i < count; ++i) {
                    std::string name = io::read_string(is, source, copt_max_name, "a state name");
                    tensor<T> value = io::read_tensor<T>(is, source, cognitive::layout::row_major, false);
                    staged[k].push_back(state_slot<T>{std::move(name), std::move(value)});
                }
            }

            self.import_state(loaded, staged, source);     // checks the state, then replaces it: it throws before changing anything
            config_ = loaded;
        }
    };
}