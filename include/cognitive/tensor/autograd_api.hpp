#pragma once

#include <memory>

#include <cognitive/autograd/engine.hpp>
#include <cognitive/autograd/node.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file autograd_api.hpp
 * @brief requires_grad, grad, zero_grad, backward: the autograd face of a tensor.
 */

namespace cognitive {
    template<typename T>
    void tensor<T>::init_leaf_grad() {
        if constexpr (!autograd::differentiable<T>) {
            log::raise<log::code::grad_needs_float>("requires_grad");
        } else {
            grad_fn_ = std::make_shared<autograd::accumulate_node<T>>();
            data_->set_leaf(true);
        }
    }

    template<typename T>
    bool tensor<T>::is_leaf() const noexcept { return !grad_fn_ || grad_fn_->is_leaf(); }

    template<typename T>
    void tensor<T>::set_requires_grad(bool enable) {
        if (enable) {
            if (!grad_fn_) init_leaf_grad();
        } else if (grad_fn_) {
            if (!grad_fn_->is_leaf()) log::raise<log::code::requires_grad_nonleaf>("set_requires_grad()");
            grad_fn_.reset();
            data_->set_leaf(false);
        }
    }

    template<typename T>
    std::optional<tensor<T>> tensor<T>::grad() const {
        if (!grad_fn_ || !grad_fn_->is_leaf()) return std::nullopt;
        if constexpr (autograd::differentiable<T>) {
            auto stored = static_cast<autograd::accumulate_node<T>&>(*grad_fn_).grad();
            if (stored) return stored->as_const();   // a read-only window onto the gradient
        }
        return std::nullopt;
    }

    template<typename T>
    void tensor<T>::zero_grad() {
        if constexpr (autograd::differentiable<T>) {
            if (grad_fn_ && grad_fn_->is_leaf()) static_cast<autograd::accumulate_node<T>&>(*grad_fn_).reset();
        }
    }

    template<typename T>
    std::string_view tensor<T>::grad_fn_name() const noexcept {
        return grad_fn_ && !grad_fn_->is_leaf() ? grad_fn_->name() : std::string_view{};
    }

    template<typename T>
    void tensor<T>::backward(bool retain_graph) requires properties::fractional_number<T> {
        if (!grad_fn_) log::raise<log::code::backward_no_grad>("backward()");
        if (size_ != 1) log::raise<log::code::backward_non_scalar>("backward()", shape_text(geo_.shape));
        autograd::run_backward(autograd::access::current(*this, "backward()"), ones(geo_.shape), retain_graph);
    }

    template<typename T>
    void tensor<T>::backward(const tensor& grad, bool retain_graph) requires properties::fractional_number<T> {
        if (!grad_fn_) log::raise<log::code::backward_no_grad>("backward()");
        if (grad.shape() != geo_.shape) {
            log::raise<log::code::backward_shape>("backward()", shape_text(grad.shape()), shape_text(geo_.shape));
        }
        autograd::run_backward(autograd::access::current(*this, "backward()"), grad, retain_graph);
    }
}
