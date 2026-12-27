#pragma once

/**
 * @file autograd/opencl.hpp
 * @brief Autograd of the OpenCL tensor. The graph and engine are those of the CPU (autograd/); the backward
 *        functions compute with OpenCL tensors, so gradients are made and stay in device memory.
 *
 * The gradient rules (ties, zero, NaN) are the CPU ones. Included by tensor/tensor_opencl.hpp.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/autograd/engine.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <string>

namespace cognitive {
    namespace autograd {
        template<typename T>
        struct storage_type<T, device::kind::opencl> { using type = device::opencl::buffer<T>; };
    }

    // ---- the tensor's autograd interface ------------------------------------
    template<typename T>
    void tensor<T, device::kind::opencl>::set_requires_grad(bool enable) {
        if (enable) {
            if (grad_fn_) return;
            if constexpr (!autograd::differentiable<T>) {
                log::raise<log::code::grad_needs_float>("requires_grad");
            } else {
                require_storage("set_requires_grad()");
                grad_fn_ = std::make_shared<autograd::accumulate_node<T, device::kind::opencl>>();
            }
        } else if (grad_fn_) {
            if (!grad_fn_->is_leaf()) log::raise<log::code::requires_grad_nonleaf>("set_requires_grad()");
            grad_fn_.reset();
        }
    }

    template<typename T>
    auto tensor<T, device::kind::opencl>::grad() const -> std::optional<tensor> {
        if constexpr (autograd::differentiable<T>) {
            if (grad_fn_ && grad_fn_->is_leaf()) {
                auto stored = static_cast<autograd::accumulate_node<T, device::kind::opencl>&>(*grad_fn_).grad();
                if (stored) return stored->as_const();
            }
        }
        return std::nullopt;
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::zero_grad() {
        if constexpr (autograd::differentiable<T>) {
            if (grad_fn_ && grad_fn_->is_leaf()) {
                static_cast<autograd::accumulate_node<T, device::kind::opencl>&>(*grad_fn_).reset();
            }
        }
    }

    template<typename T>
    std::string_view tensor<T, device::kind::opencl>::grad_fn_name() const noexcept {
        return grad_fn_ && !grad_fn_->is_leaf() ? grad_fn_->name() : std::string_view{};
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::backward(bool retain_graph) requires properties::fractional_number<T> {
        if (!grad_fn_) log::raise<log::code::backward_no_grad>("backward()");
        if (size_ != 1) log::raise<log::code::backward_non_scalar>("backward()", shape_text(geo_.shape));
        tensor seed(context(), geo_.shape, cognitive::layout::row_major);
        seed.fill(T{1});
        autograd::run_backward(autograd::access::current(*this, "backward()"), seed, retain_graph);
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::backward(const tensor& grad, bool retain_graph)
        requires properties::fractional_number<T>
    {
        if (!grad_fn_) log::raise<log::code::backward_no_grad>("backward()");
        if (grad.shape() != geo_.shape) {
            log::raise<log::code::backward_shape>("backward()", shape_text(grad.shape()), shape_text(geo_.shape));
        }
        require_same_context(*this, grad, "backward()");
        autograd::run_backward(autograd::access::current(*this, "backward()"), grad, retain_graph);
    }

    // ---- helpers ------------------------------------------------------------
    template<typename T>
    auto tensor<T, device::kind::opencl>::sum_to(tensor g, const shape_t& target) -> tensor {
        while (g.ndim() > target.size()) g = g.sum(0);
        for (std::size_t d = 0; d < target.size(); ++d) {
            if (target[d] == 1 && g.shape()[d] != 1) g = g.sum(static_cast<std::ptrdiff_t>(d), true);
        }
        return g;
    }

    // ---- backward rules ------------------------------------------------------
    template<typename T>
    void tensor<T, device::kind::opencl>::record_unary(tensor& out, detail::cl::unary_op op) const {
        if constexpr (autograd::differentiable<T>) {
            if (!autograd::needs_graph(*this)) return;
            using u = detail::cl::unary_op;
            // Which values the slope reads (autograd refuses the backward if they were overwritten).
            const char* name = "";
            bool read_x = false, read_y = false;
            switch (op) {
                case u::identity:   name = "Copy"; break;
                case u::neg:        name = "Neg"; break;
                case u::abs:        name = "Abs"; read_x = true; break;
                case u::sign:       name = "Sign"; break;
                case u::square:     name = "Square"; read_x = true; break;
                case u::sqrt:       name = "Sqrt"; read_y = true; break;
                case u::exp:        name = "Exp"; read_y = true; break;
                case u::log:        name = "Log"; read_x = true; break;
                case u::floor:      name = "Floor"; break;
                case u::ceil:       name = "Ceil"; break;
                case u::trunc:      name = "Trunc"; break;
                case u::round:      name = "Round"; break;
                case u::sin:        name = "Sin"; read_x = true; break;
                case u::cos:        name = "Cos"; read_x = true; break;
                case u::tan:        name = "Tan"; read_y = true; break;
                case u::asin:       name = "Asin"; read_x = true; break;
                case u::acos:       name = "Acos"; read_x = true; break;
                case u::atan:       name = "Atan"; read_x = true; break;
                case u::sinh:       name = "Sinh"; read_x = true; break;
                case u::cosh:       name = "Cosh"; read_x = true; break;
                case u::tanh:       name = "Tanh"; read_y = true; break;
                case u::asinh:      name = "Asinh"; read_x = true; break;
                case u::acosh:      name = "Acosh"; read_x = true; break;
                case u::atanh:      name = "Atanh"; read_x = true; break;
                case u::cbrt:       name = "Cbrt"; read_y = true; break;
                case u::rsqrt:      name = "Rsqrt"; read_y = true; break;
                case u::reciprocal: name = "Reciprocal"; read_y = true; break;
                case u::log2:       name = "Log2"; read_x = true; break;
                case u::log10:      name = "Log10"; read_x = true; break;
                case u::exp2:       name = "Exp2"; read_y = true; break;
                case u::erf:        name = "Erf"; read_x = true; break;
            }
            autograd::record(out, name, std::array<const tensor*, 1>{this},
                             {read_x ? this : nullptr, read_y ? &out : nullptr},
                             [x = detach(), y = out.detach(), op](const tensor& g) {
                const T one{1}, two{2};
                const T ln2 = static_cast<T>(0.693147180559945309417L), ln10 = static_cast<T>(2.30258509299404568402L);
                const auto slope = [&]() -> tensor {
                    switch (op) {
                        case u::erf:        return g * (-(x * x)).exp() * static_cast<T>(1.128379167095512573896L);
                        case u::identity:   return g;
                        case u::neg:        return -g;
                        case u::abs:        return g * x.sign();
                        case u::square:     return g * (x + x);
                        case u::sqrt:       return g / (y + y);
                        case u::exp:        return g * y;
                        case u::log:        return g / x;
                        case u::sin:        return g * x.cos();
                        case u::cos:        return -(g * x.sin());
                        case u::tan:        return g * (one + y * y);
                        case u::asin:       return g / (one - x * x).sqrt();
                        case u::acos:       return -(g / (one - x * x).sqrt());
                        case u::atan:       return g / (one + x * x);
                        case u::sinh:       return g * x.cosh();
                        case u::cosh:       return g * x.sinh();
                        case u::tanh:       return g * (one - y * y);
                        case u::asinh:      return g / (x * x + one).sqrt();
                        case u::acosh:      return g / ((x - one).sqrt() * (x + one).sqrt());
                        case u::atanh:      return g / (one - x * x);
                        case u::cbrt:       return g / (static_cast<T>(3) * y * y);
                        case u::rsqrt:      return g * (-(y * y * y) / two);
                        case u::reciprocal: return g * -(y * y);
                        case u::log2:       return g / (x * ln2);
                        case u::log10:      return g / (x * ln10);
                        case u::exp2:       return g * (y * ln2);
                        // sign, floor, ceil, trunc, round: piecewise constant
                        default:            return g * T{};
                    }
                };
                return autograd::grad_list<T, device::kind::opencl>{slope()};
            });
        }
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_scalar(tensor& out, const tensor& a, const T& s, bool reversed,
                                                        detail::cl::binary_op op) {
        if constexpr (autograd::differentiable<T>) {
            if (!autograd::needs_graph(a)) return;
            using bin = detail::cl::binary_op;
            const char* name = "";
            bool read_x = false;
            switch (op) {
                case bin::add:     name = "Add"; break;
                case bin::sub:     name = "Sub"; break;
                case bin::mul:     name = "Mul"; break;
                case bin::div:     name = "Div"; read_x = reversed; break;
                case bin::maximum: name = "Maximum"; read_x = true; break;
                case bin::minimum: name = "Minimum"; read_x = true; break;
                case bin::pow:     name = "Pow"; read_x = true; break;
                default: return;
            }
            autograd::record(out, name, std::array<const tensor*, 1>{&a}, {read_x ? &a : nullptr},
                             [x = a.detach(), s, reversed, op](const tensor& g) {
                tensor r = g;
                switch (op) {
                    case bin::sub:     if (reversed) r = -g; break;
                    case bin::mul:     r = g * s; break;
                    case bin::div:     r = reversed ? -((g * s) / (x * x)) : g / s; break;
                    case bin::maximum: r = g * zip_scalar(x, s, false, bin::share_max); break;
                    case bin::minimum: r = g * zip_scalar(x, s, false, bin::share_min); break;
                    case bin::pow:     r = g * zip_scalar(x, s, reversed, reversed ? bin::pow_de : bin::pow_dx); break;
                    default: break;   // add
                }
                return autograd::grad_list<T, device::kind::opencl>{std::move(r)};
            });
        }
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_binary(tensor& out, const tensor& a, const tensor& b,
                                                        detail::cl::binary_op op) {
        if constexpr (autograd::differentiable<T>) {
            if (!autograd::needs_graph(a, b)) return;
            using bin = detail::cl::binary_op;
            const bool na = a.requires_grad(), nb = b.requires_grad();
            const char* name = "";
            const tensor* save_a = nullptr;
            const tensor* save_b = nullptr;
            switch (op) {
                case bin::add:     name = "Add"; break;
                case bin::sub:     name = "Sub"; break;
                case bin::mul:     name = "Mul"; if (nb) save_a = &a; if (na) save_b = &b; break;
                case bin::div:     name = "Div"; if (nb) save_a = &a; save_b = &b; break;
                case bin::maximum: name = "Maximum"; save_a = &a; save_b = &b; break;
                case bin::minimum: name = "Minimum"; save_a = &a; save_b = &b; break;
                case bin::pow:     name = "Pow"; save_a = &a; save_b = &b; break;
                default: return;   // backward helpers are never recorded
            }
            autograd::record(out, name, std::array<const tensor*, 2>{&a, &b}, {save_a, save_b},
                             [x = a.detach(), y = b.detach(), na, nb, op](const tensor& g) {
                autograd::grad_list<T, device::kind::opencl> r(2);
                const auto with = [](const tensor& l, const tensor& rhs, bin helper) {
                    return zip(l, rhs, helper, "backward()");
                };
                if (na) {
                    tensor ga = g;
                    if (op == bin::mul) ga = g * y;
                    else if (op == bin::div) ga = g / y;
                    else if (op == bin::maximum) ga = g * with(x, y, bin::share_max);
                    else if (op == bin::minimum) ga = g * with(x, y, bin::share_min);
                    else if (op == bin::pow) ga = g * with(x, y, bin::pow_dx);
                    r[0] = sum_to(std::move(ga), x.shape());
                }
                if (nb) {
                    tensor gb = g;
                    if (op == bin::sub) gb = -g;
                    else if (op == bin::mul) gb = g * x;
                    else if (op == bin::div) gb = -((g * x) / (y * y));
                    else if (op == bin::maximum) gb = g * with(y, x, bin::share_max);
                    else if (op == bin::minimum) gb = g * with(y, x, bin::share_min);
                    else if (op == bin::pow) gb = g * with(x, y, bin::pow_de);
                    r[1] = sum_to(std::move(gb), y.shape());
                }
                return r;
            });
        }
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_view(tensor& out, const geometry& target, std::string_view name) const {
        if constexpr (autograd::differentiable<T>) {
            bool repeats = false;   // only expand() reads one element several times
            for (std::size_t d = 0; d < target.shape.size(); ++d) repeats |= target.shape[d] > 1 && target.stride[d] == 0;
            autograd::record(out, std::string(name), std::array<const tensor*, 1>{this},
                             [shape = geo_.shape, target, repeats](const tensor& g) {
                if (repeats) return autograd::grad_list<T, device::kind::opencl>{sum_to(g, shape)};
                tensor result(g.context(), shape, cognitive::layout::row_major);
                result.fill(T{});
                tensor window(result.data_, target, cognitive::layout::row_major, false);
                run_unary(g, window, detail::cl::unary_op::identity);
                return autograd::grad_list<T, device::kind::opencl>{std::move(result)};
            });
        }
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_copy(tensor& out) const {
        record_unary(out, detail::cl::unary_op::identity);
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_matmul(tensor& out, const tensor& other) const {
        if constexpr (autograd::differentiable<T>) {
            if (!autograd::needs_graph(*this, other)) return;
            const bool na = requires_grad(), nb = other.requires_grad();
            autograd::record(out, "MatMul", std::array<const tensor*, 2>{this, &other},
                             {nb ? this : nullptr, na ? &other : nullptr},
                             [a = detach(), b = other.detach(), na, nb](const tensor& g) {
                autograd::grad_list<T, device::kind::opencl> r(2);
                const bool av = a.ndim() == 1, bv = b.ndim() == 1;

                // Work with matrices: a -> (.., M, K), b -> (.., K, N), g -> (.., M, N).
                const tensor a2 = av ? a.unsqueeze(0) : a;
                const tensor b2 = bv ? b.unsqueeze(-1) : b;
                tensor g2 = g;
                if (av) g2 = g2.unsqueeze(static_cast<std::ptrdiff_t>(g2.ndim() - (bv ? 0 : 1)));
                if (bv) g2 = g2.unsqueeze(static_cast<std::ptrdiff_t>(g2.ndim()));

                if (na) {
                    tensor ga = sum_to(g2.matmul(b2.transpose(-2, -1)), a2.shape());
                    r[0] = av ? ga.squeeze(0) : ga;
                }
                if (nb) {
                    tensor gb = sum_to(a2.transpose(-2, -1).matmul(g2), b2.shape());
                    r[1] = bv ? gb.squeeze(-1) : gb;
                }
                return r;
            });
        }
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_clamp(tensor& out, const T* lo, const T* hi) const {
        if constexpr (autograd::differentiable<T>) {
            if (!autograd::needs_graph(*this)) return;
            const std::optional<T> low = lo ? std::optional<T>(*lo) : std::nullopt;
            const std::optional<T> high = hi ? std::optional<T>(*hi) : std::nullopt;
            autograd::record(out, "Clamp", std::array<const tensor*, 1>{this}, {this},
                             [x = detach(), low, high](const tensor& g) {
                using bin = detail::cl::binary_op;
                tensor r = g;   // 1 where lo <= x <= hi, else 0
                if (low) r = r * zip_scalar(x, *low, false, bin::not_less);
                if (high) r = r * zip_scalar(x, *high, true, bin::not_less);
                return autograd::grad_list<T, device::kind::opencl>{std::move(r)};
            });
        }
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_reduce(tensor& out, detail::cl::reduce_op op, std::size_t divisor) const {
        if constexpr (autograd::differentiable<T>) {
            if (!autograd::needs_graph(*this)) return;
            if (op == detail::cl::reduce_op::sum) {
                autograd::record(out, divisor == 1 ? "Sum" : "Mean", std::array<const tensor*, 1>{this},
                                 [shape = geo_.shape, divisor](const tensor& g) {
                    tensor spread(g.context(), shape, cognitive::layout::row_major);
                    run_unary(g, spread, detail::cl::unary_op::identity);
                    if (divisor > 1) spread /= static_cast<T>(divisor);
                    return autograd::grad_list<T, device::kind::opencl>{std::move(spread)};
                });
                return;
            }
            // max / min: shared evenly between ties. The extreme is copied: `out` may be overwritten later.
            tensor best(context(), shape_t{}, cognitive::layout::row_major);
            run_unary(out, best, detail::cl::unary_op::identity);
            autograd::record(out, op == detail::cl::reduce_op::max ? "Max" : "Min", std::array<const tensor*, 1>{this},
                             {this}, [x = detach(), best](const tensor& g) {
                const tensor mask = zip(x, best, detail::cl::binary_op::same_extreme, "backward()");
                return autograd::grad_list<T, device::kind::opencl>{mask * (g / mask.sum())};
            });
        }
    }

    template<typename T>
    void tensor<T, device::kind::opencl>::record_reduce_dim(tensor& out, std::size_t d, bool keepdim,
                                                            detail::cl::reduce_op op, bool mean) const {
        if constexpr (autograd::differentiable<T>) {
            if (!autograd::needs_graph(*this)) return;
            const auto axis = static_cast<std::ptrdiff_t>(d);
            if (op == detail::cl::reduce_op::sum) {
                autograd::record(out, mean ? "MeanDim" : "SumDim", std::array<const tensor*, 1>{this},
                                 [shape = geo_.shape, axis, keepdim, mean](const tensor& g) {
                    const tensor kept = keepdim ? g : g.unsqueeze(axis);
                    tensor spread(g.context(), shape, cognitive::layout::row_major);
                    run_unary(kept, spread, detail::cl::unary_op::identity);
                    const std::size_t extent = shape[static_cast<std::size_t>(axis)];
                    if (mean && extent > 1) spread /= static_cast<T>(extent);
                    return autograd::grad_list<T, device::kind::opencl>{std::move(spread)};
                });
                return;
            }
            autograd::record(out, op == detail::cl::reduce_op::max ? "MaxDim" : "MinDim",
                             std::array<const tensor*, 1>{this}, {this},
                             [x = detach(), d, op](const tensor& g) {
                tensor result(x.context(), x.shape(), cognitive::layout::row_major);
                result.fill(T{});
                shape_t kept = x.shape(), x_stride = x.stride(), r_stride = result.stride();
                const auto at = static_cast<std::ptrdiff_t>(d);
                kept.erase(kept.begin() + at);
                x_stride.erase(x_stride.begin() + at);
                r_stride.erase(r_stride.begin() + at);
                const std::size_t lanes = g.size();
                if (lanes > 0 && result.size() > 0) {
                    const tensor packed = g.copy();
                    detail::cl::kernel<T>(x.context(), "scatter_extreme", static_cast<int>(op)).run(
                        lanes, *x.data_, *packed.data_, *result.data_, static_cast<cl_uint>(kept.size()), pack(kept),
                        pack(x_stride), static_cast<cl_ulong>(x.offset()), pack(r_stride),
                        static_cast<cl_ulong>(x.shape()[d]), static_cast<cl_ulong>(x.stride()[d]),
                        static_cast<cl_ulong>(result.stride()[d]));
                }
                return autograd::grad_list<T, device::kind::opencl>{std::move(result)};
            });
        }
    }
}
#endif
