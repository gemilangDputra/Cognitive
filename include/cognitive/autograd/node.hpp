#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cognitive/core/definition.hpp>
#include <cognitive/log/report.hpp>

/**
 * @file node.hpp
 * @brief Graph nodes: what a tensor remembers about how it was made.
 *
 *  - `function_node`  : the result of an operation. Holds the backward
 *                       function and one edge per input.
 *  - `accumulate_node`: a leaf (a tensor the user made with `requires_grad`).
 *                       Owns the accumulated gradient.
 *
 * A tensor points at the node that produced it (`grad_fn`), a node points at
 * the nodes of its inputs (`next`, null for inputs that need no gradient).
 */

namespace cognitive::autograd {
    /// One optional gradient per input of a node.
    template<typename T>
    using grad_list = std::vector<std::optional<tensor<T>>>;

    template<typename T>
    class node {
    public:
        virtual ~node() = default;

        /// Maps the gradient of this node's output to one gradient per input.
        virtual grad_list<T> apply(const tensor<T>& grad_output) = 0;

        virtual std::string_view name() const noexcept = 0;
        virtual bool is_leaf() const noexcept { return false; }

        /// Frees what the backward function captured (saved tensors).
        virtual void release() noexcept {}

        std::vector<std::shared_ptr<node>> next;
    };

    template<typename T>
    class accumulate_node final : public node<T> {
    public:
        grad_list<T> apply(const tensor<T>& grad_output) override {
            accumulate(grad_output);
            return {};
        }

        std::string_view name() const noexcept override { return "AccumulateGrad"; }
        bool is_leaf() const noexcept override { return true; }

        /// `grad += g` (the first gradient is copied so it owns its memory).
        void accumulate(const tensor<T>& g) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (grad_) {
                grad_ = *grad_ + g;
            } else {
                grad_.emplace(g.copy());
            }
        }

        std::optional<tensor<T>> grad() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return grad_;
        }

        void reset() {
            std::lock_guard<std::mutex> lock(mutex_);
            grad_.reset();
        }

    private:
        mutable std::mutex mutex_;
        std::optional<tensor<T>> grad_;
    };

    template<typename T>
    class function_node final : public node<T> {
    public:
        using backward_fn = std::function<grad_list<T>(const tensor<T>&)>;

        function_node(std::string name, backward_fn backward)
            : name_(std::move(name)), backward_(std::move(backward)) {}

        grad_list<T> apply(const tensor<T>& grad_output) override {
            if (!backward_) log::raise<log::code::graph_released>("backward()");
            return backward_(grad_output);
        }

        std::string_view name() const noexcept override { return name_; }
        void release() noexcept override { backward_ = nullptr; }

    private:
        std::string name_;
        backward_fn backward_;
    };
}
