#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <initializer_list>
#include <memory>
#include <span>
#include <type_traits>
#include <string>
#include <utility>

#include <cognitive/autograd/mode.hpp>
#include <cognitive/autograd/node.hpp>
#include <cognitive/tensor/definition.hpp>
#include <cognitive/properties/is_number_like.hpp>

namespace cognitive::autograd {
    /// Element types that can carry gradients: anything that behaves like a
    /// real number (keeps fractions, `+ - * /`, unary `-`).
    template<typename T>
    concept differentiable = properties::fractional_number<T>;

    /// Private door into a tensor's graph link and storage (tensor befriends this struct).
    struct access {
        template<typename T>
        static const std::shared_ptr<node<T>>& grad_fn(const tensor<T>& t) noexcept { return t.grad_fn_; }

        /// The node of `t`, refused when `t`'s values were written to (through any handle) after it was made.
        template<typename T>
        static const std::shared_ptr<node<T>>& current(const tensor<T>& t, std::string_view where) {
            const auto& n = t.grad_fn_;
            if (n && !n->is_leaf() && t.data_->version() != n->output_version) {
                log::raise<log::code::saved_tensor_modified>(where, n->name(), n->output_version, t.data_->version());
            }
            return n;
        }

        template<typename T>
        static void set_grad_fn(tensor<T>& t, std::shared_ptr<node<T>> n) noexcept { t.grad_fn_ = std::move(n); }

        template<typename T>
        static const std::shared_ptr<memory::storage<T>>& storage_of(const tensor<T>& t) noexcept { return t.data_; }
    };

    /// Which values the slope of an element-wise function reads: its input `x`, its output `y`, both or neither.
    enum class saved_values { none, input, output, both };

    /// True when an operation on `inputs` has to be recorded.
    template<typename T, typename... Ts>
    bool needs_graph(const tensor<T>& first, const Ts&... rest) noexcept {
        return is_grad_enabled() && (first.requires_grad() || ... || rest.requires_grad());
    }

    /// The same for a list whose length is only known at run time (`cat`, `stack`).
    template<typename T>
    bool needs_graph(std::span<const tensor<T>> inputs) noexcept {
        if (!is_grad_enabled()) return false;
        return std::any_of(inputs.begin(), inputs.end(), [](const tensor<T>& t) { return t.requires_grad(); });
    }

    /**
     * @brief Makes `out` the result of `name(inputs...)` with the given backward.
     *
     * Call it only for `differentiable` element types and when
     * `needs_graph(inputs...)` is true. `backward` maps the output gradient
     * to one `optional` gradient per input, in the order of `inputs`.
     *
     * `saved` lists the tensors whose *values* `backward` reads (null entries are skipped). Their storages are
     * version-checked when the backward runs, so an in-place change after the forward pass is reported
     * (`saved_tensor_modified`) instead of giving a wrong gradient. A saved output is passed as `&out` (the
     * `detach()`ed copy in the closure shares its storage). List only what the backward really reads: changing
     * a tensor that is not listed is allowed.
     */
    template<typename T, typename Backward>
    void record(tensor<T>& out, std::string name, std::span<const tensor<T>* const> inputs,
                std::initializer_list<const std::type_identity_t<tensor<T>>*> saved, Backward&& backward) {
        auto n = std::make_shared<function_node<T>>(std::move(name), std::forward<Backward>(backward));
        n->next.reserve(inputs.size());
        for (const tensor<T>* input : inputs) n->next.push_back(access::current(*input, "autograd::record()"));
        for (const tensor<T>* s : saved) {
            if (s) n->save(access::storage_of(*s));
        }
        n->output_version = access::storage_of(out)->version();
        access::set_grad_fn<T>(out, std::move(n));
    }

    /// The same for a backward that reads no values of the inputs (`a + b`, views, `sum`, `cat`).
    template<typename T, typename Backward>
    void record(tensor<T>& out, std::string name, std::span<const tensor<T>* const> inputs,
                Backward&& backward) {
        record(out, std::move(name), inputs, {}, std::forward<Backward>(backward));
    }

    /// Fixed number of inputs (a `std::array`): the common case, forwards to the span form above.
    template<typename T, std::size_t N, typename Backward>
    void record(tensor<T>& out, std::string name, std::array<const tensor<T>*, N> inputs,
                std::initializer_list<const std::type_identity_t<tensor<T>>*> saved, Backward&& backward) {
        record(out, std::move(name), std::span<const tensor<T>* const>(inputs.data(), N), saved,
               std::forward<Backward>(backward));
    }

    template<typename T, std::size_t N, typename Backward>
    void record(tensor<T>& out, std::string name, std::array<const tensor<T>*, N> inputs,
                Backward&& backward) {
        record(out, std::move(name), inputs, {}, std::forward<Backward>(backward));
    }
}
