#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <memory>
#include <string>
#include <utility>

#include <cognitive/autograd/mode.hpp>
#include <cognitive/autograd/node.hpp>
#include <cognitive/core/definition.hpp>
#include <cognitive/properties/is_number_like.hpp>

namespace cognitive::autograd {
    /// Element types that can carry gradients: anything that behaves like a
    /// real number (keeps fractions, `+ - * /`, unary `-`).
    template<typename T>
    concept differentiable = properties::fractional_number<T>;

    /// Private door into a tensor's graph link (tensor befriends this struct).
    struct access {
        template<typename T>
        static const std::shared_ptr<node<T>>& grad_fn(const tensor<T>& t) noexcept { return t.grad_fn_; }

        template<typename T>
        static void set_grad_fn(tensor<T>& t, std::shared_ptr<node<T>> n) noexcept { t.grad_fn_ = std::move(n); }
    };

    /// True when an operation on `inputs` has to be recorded.
    template<typename T, typename... Ts>
    bool needs_graph(const tensor<T>& first, const Ts&... rest) noexcept {
        return is_grad_enabled() && (first.requires_grad() || ... || rest.requires_grad());
    }

    /**
     * @brief Makes `out` the result of `name(inputs...)` with the given backward.
     *
     * Call it only for `differentiable` element types and when
     * `needs_graph(inputs...)` is true. `backward` maps the output gradient
     * to one `optional` gradient per input, in the order of `inputs`.
     */
    template<typename T, std::size_t N, typename Backward>
    void record(tensor<T>& out, std::string name, std::array<const tensor<T>*, N> inputs,
                Backward&& backward) {
        auto n = std::make_shared<function_node<T>>(std::move(name), std::forward<Backward>(backward));
        n->next.reserve(N);
        for (const tensor<T>* input : inputs) n->next.push_back(access::grad_fn(*input));
        access::set_grad_fn<T>(out, std::move(n));
    }
}
