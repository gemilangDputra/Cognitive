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
 * Gradient clipping: `set_grad_clip_norm` (global L2 norm over all parameters) or `set_grad_clip_value`
 * (each element to [-limit, limit]) applies inside every `step()`. The stored gradients are not changed, and
 * the setting is not written to `.copt` files. A derived optimizer calls `prepare_clip()` and `clipped()`.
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
 *     std::vector<state_slot<T, D>> export_state(std::size_t k) const;   // the state tensors of parameter k
 *     void import_state(const Config&, std::vector<std::vector<state_slot<T, D>>>&, std::string_view source);
 *                                                                      // checks them, then replaces the state
 */

#include <optional>
#include <span>
#include <cognitive_learn/device_checks.hpp>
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
#include <cognitive/geometry/layout.hpp>
#include <cognitive/geometry/iterate.hpp>           // for_each_offset
#include <cognitive/ops/clamp.hpp>              // clamp()
#include <cognitive/geometry/text.hpp>
#include <cognitive/io/codec.hpp>
#include <cognitive/io/load.hpp>
#include <cognitive/io/save.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/optimizer/copt.hpp>

namespace cognitive::learn::optimizer {
    /// One named state tensor of one parameter, such as the `m` of Adam. What is saved in a `.copt` file.
    template<typename T, device::kind D = device::kind::cpu>
    struct state_slot {
        std::string name;
        tensor<T, D> value;
    };

    /**
     * @brief Common state and behavior of optimizers.
     * @tparam Derived the optimizer class itself (CRTP).
     * @tparam T       element type of the parameters.
     * @tparam Config  config type, must satisfy `optimizer_config_like`.
     * @tparam D       device of the parameters and of the state.
     */
    template<typename Derived, typename T, typename Config, device::kind D = device::kind::cpu>
    class optimizer_base {
        public:
        /// Element type of the parameters (checked by `optimizer_like`).
        using value_type = T;
        /// Config type this optimizer is built from (checked by `optimizer_like`).
        using config_type = Config;
        /// Device of the parameters and of the state tensors.
        static constexpr device::kind device_kind = D;

        /// @param config hyperparameters, copied.
        explicit optimizer_base(const Config& config) : config_(config) {
            const T lr = config.learning_rate;
            if (!(lr > T{0}) || !std::isfinite(lr)) log::raise<log::code::learning_rate_invalid>("optimizer", lr);
        }

        /**
         * @brief Registers a parameter to update.
         * @param param parameter tensor. The optimizer keeps a pointer, so it must outlive the optimizer.
         */
        void add_param(tensor<T, D>& param) {
            params_.push_back(&param);
        }

        /// Clears the gradient of every registered parameter.
        void zero_grad() {
            for (tensor<T, D>* p : params_) p->zero_grad();
        }

        /// Scales all gradients together so their global L2 norm is at most `max_norm`.
        /// Replaces any value clipping. A step whose norm is NaN or Inf is skipped with a warning.
        void set_grad_clip_norm(T max_norm) { set_clip(clip_mode::norm, max_norm); }

        /// Clamps every gradient element to `[-limit, limit]`. Replaces any norm clipping.
        void set_grad_clip_value(T limit) { set_clip(clip_mode::value, limit); }

        /// Turns gradient clipping off.
        void clear_grad_clip() noexcept { clip_mode_ = clip_mode::none; }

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
        static const tensor<T, D>* find_slot(const std::vector<state_slot<T, D>>& slots, std::string_view name) {
            for (const state_slot<T, D>& s : slots) {
                if (s.name == name) return &s.value;
            }
            return nullptr;
        }

        /// The slot `name` of `slots`. Call `expect_slots` first.
        static const tensor<T, D>& slot(const std::vector<state_slot<T, D>>& slots, std::string_view name) {
            return *find_slot(slots, name);
        }

        /// Checks that the slots of parameter `k` are exactly `names`, each once, in any order (`io_mismatch` otherwise).
        static void expect_slots(const std::vector<state_slot<T, D>>& slots, std::initializer_list<std::string_view> names,
                                 std::size_t k, std::string_view source) {
            bool ok = slots.size() == names.size();
            for (std::string_view n : names) ok = ok && find_slot(slots, n) != nullptr;
            if (ok) return;
            std::string expected;
            for (std::string_view n : names) expected += (expected.empty() ? "" : ", ") + std::string(n);
            std::string got;
            for (const state_slot<T, D>& s : slots) got += (got.empty() ? "" : ", ") + s.name;
            log::raise<log::code::io_mismatch>("optimizer::load()", source,
                                               fmt::format("parameter {} has the state [{}], but this optimizer keeps [{}]", k, got, expected));
        }

        /// Checks that the state tensor `name` of parameter `k` has `shape` (`io_mismatch` otherwise).
        static void expect_shape(const tensor<T, D>& value, const shape_t& shape, std::string_view name, std::size_t k,
                                 std::string_view source) {
            if (value.shape() == shape) return;
            log::raise<log::code::io_mismatch>("optimizer::load()", source,
                                               fmt::format("the state '{}' of parameter {} has shape {}, but the parameter has shape {}",
                                                           name, k, shape_text(value.shape()), shape_text(shape)));
        }

        /// Call once at the start of `step()`. False means the step must be skipped.
        bool prepare_clip() {
            clip_scale_ = 1.0L;
            device_scale_.reset();
            if (clip_mode_ != clip_mode::norm) return true;
            if constexpr (D != device::kind::cpu && !cognitive::learn::config::device_checks) {
                clip_on_device();
                return true;
            }
            long double total = 0.0L;
            for (tensor<T, D>* p : params_) {
                if (!p->grad()) continue;
                const tensor<T, D> g = *p->grad();
                if (g.size() == 0) continue;
                if constexpr (D == device::kind::cpu) {
                    const auto access = g.request_read();
                    const T* data = access.data();
                    cognitive::detail::for_each_offset(g.shape(), [&](std::size_t at) {
                        const auto x = static_cast<long double>(data[at]);
                        total += x * x;
                    }, cognitive::detail::operand{&g.stride(), g.offset()});
                } else {
                    // Reduced on the device; only one number comes back (this waits).
                    const auto n = static_cast<long double>(g.norm().item());
                    total += n * n;
                }
            }
            const long double norm = std::sqrt(total);
            if (!std::isfinite(norm)) {
                log::warn<log::code::grad_norm_non_finite>("optimizer::step()");
                return false;
            }
            const auto limit = static_cast<long double>(clip_limit_);
            if (norm > limit) clip_scale_ = limit / norm;
            return true;
        }

        /// Norm clipping without reading anything back. A non-finite norm is not detected.
        void clip_on_device() {
            std::vector<tensor<T, D>> norms;
            for (tensor<T, D>* p : params_) {
                if (!p->grad()) continue;
                const tensor<T, D> g = *p->grad();
                if (g.size() != 0) norms.push_back(g.norm());
            }
            if (norms.empty()) return;
            const tensor<T, D> total = norms.front().stack(std::span<const tensor<T, D>>(norms).subspan(1)).norm();
            // min(limit / total, 1); a zero norm gives 1.
            device_scale_ = (tensor<T, D>::full(shape_t{}, clip_limit_) / total).clamp(T{0}, T{1});
        }

        /// The gradient `g` after clipping. `g` itself is left unchanged.
        tensor<T, D> clipped(const tensor<T, D>& g) const {
            if (clip_mode_ == clip_mode::value) return g.clamp(T{0} - clip_limit_, clip_limit_);
            if (device_scale_) return g * *device_scale_;
            if (clip_scale_ < 1.0L) return g * static_cast<T>(clip_scale_);
            return g;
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
        std::vector<tensor<T, D>*> params_;

        private:
        enum class clip_mode { none, norm, value };

        void set_clip(clip_mode mode, T limit) {
            if (!(limit > T{0}) || !std::isfinite(limit)) log::raise<log::code::grad_clip_invalid>("optimizer", limit);
            clip_mode_ = mode;
            clip_limit_ = limit;
        }

        clip_mode clip_mode_ = clip_mode::none;
        T clip_limit_ = T{0};
        long double clip_scale_ = 1.0L;
        /// The norm clipping factor as a device value, when it is not read back.
        std::optional<tensor<T, D>> device_scale_;

        void write_state(std::ostream& os, std::string_view source) const {
            static_assert(io::serializable<T>, "save needs an element type with an io::codec (see cognitive/io/codec.hpp)");
            const Derived& self = static_cast<const Derived&>(*this);

            copt_info info;
            info.optimizer = std::string(Derived::kind);
            info.dtype = std::string(io::codec<T>::name);
            Config copy = config_;
            Derived::visit_config(copy, [&](std::string_view name, T& value) {
                // An optional one that is off is left out, so such files keep their earlier bytes.
                if constexpr (requires { Derived::optional_hyperparameter(name); }) {
                    if (Derived::optional_hyperparameter(name) && value == T{0}) return;
                }
                info.hyperparameters.push_back(hyperparameter{std::string(name), static_cast<double>(value)});
            });
            info.parameters = params_.size();
            write_copt_header(os, info, source);

            for (std::size_t k = 0; k < params_.size(); ++k) {
                const std::vector<state_slot<T, D>> slots = self.export_state(k);
                write_piece(os, source, [&](io::writer& out) { out.put<std::uint32_t>(static_cast<std::uint32_t>(slots.size())); });
                for (const state_slot<T, D>& s : slots) {
                    write_piece(os, source, [&](io::writer& out) { out.string(s.name); });
                    if constexpr (D == device::kind::cpu) {
                        io::write_tensor(os, s.value, source);
                    } else {
                        io::write_tensor(os, s.value.to_host(), source);   // the file does not depend on the device
                    }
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
                for (const hyperparameter& h : info.hyperparameters) {
                    if (h.name != name) continue;
                    ++known;
                    value = static_cast<T>(h.value);
                    if (!std::isfinite(value)) {
                        log::raise<log::code::io_corrupt>(where, source, fmt::format("the hyperparameter '{}' is not a finite number", name));
                    }
                    return;
                }
                // Added after version 1 files were written: a file without it means "off".
                if constexpr (requires { Derived::optional_hyperparameter(name); }) {
                    if (Derived::optional_hyperparameter(name)) {
                        value = T{0};
                        return;
                    }
                }
                ++known;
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
            std::vector<std::vector<state_slot<T, D>>> staged(params_.size());
            for (std::size_t k = 0; k < params_.size(); ++k) {
                const std::size_t count = io::read_uint<std::uint32_t>(is, source);
                if (count > copt_max_fields) {
                    log::raise<log::code::io_corrupt>(where, source, fmt::format("parameter {} claims {} state tensors, more than the {} a file can hold", k, count, copt_max_fields));
                }
                for (std::size_t i = 0; i < count; ++i) {
                    std::string name = io::read_string(is, source, copt_max_name, "a state name");
                    tensor<T, D> value = io::read_tensor<T>(is, source, cognitive::layout::row_major, false).template to<D>();
                    staged[k].push_back(state_slot<T, D>{std::move(name), std::move(value)});
                }
            }

            self.import_state(loaded, staged, source);     // checks the state, then replaces it: it throws before changing anything
            config_ = loaded;
        }
    };
}