#pragma once

/**
 * @file tensor/opencl_ops.hpp
 * @brief Comparisons, argmax / argmin, norms, `cat` / `stack` and `diag` of the OpenCL tensor.
 *
 * The rules (broadcasting, ties, NaN, errors, gradients) are those of the CPU tensor. Included by
 * tensor/tensor_opencl.hpp.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace cognitive::detail::cl {
    /// Where a number lies among the values of `T`: `lo` is the largest one not above it, `hi` the smallest
    /// one not below it. `outside` is -1 / +1 when it is below / above every value of an integer `T`.
    template<class T>
    struct bracket {
        T lo{}, hi{};
        int outside = 0;
        bool exact = true;
    };

    template<class T, class S>
    bracket<T> bracket_of(const S& s) {
        bracket<T> out;
        if constexpr (std::is_integral_v<T> && std::is_integral_v<S>) {
            if (scalar_detail::integer_fits<T>(s)) out.lo = out.hi = static_cast<T>(s);
            else out.outside = std::cmp_less(s, 0) ? -1 : 1;
        } else if constexpr (std::is_integral_v<T>) {
            const long double v = static_cast<long double>(s);
            const long double upper = std::ldexp(1.0L, std::numeric_limits<T>::digits);
            const long double lower = std::is_signed_v<T> ? -upper : 0.0L;
            if (v < lower) out.outside = -1;
            else if (v >= upper) out.outside = 1;
            else {
                const long double down = std::floor(v), up = std::ceil(v);
                if (up >= upper) out.outside = 1;   // between the largest value and the next integer
                else { out.lo = static_cast<T>(down); out.hi = static_cast<T>(up); out.exact = down == up; }
            }
        } else {
            const long double v = static_cast<long double>(s);
            const T inf = std::numeric_limits<T>::infinity();
            const T largest = std::numeric_limits<T>::max();
            if (std::isnan(v) || std::isinf(v)) {
                out.lo = out.hi = static_cast<T>(v);
            } else if (v > static_cast<long double>(largest)) {
                out.lo = largest; out.hi = inf; out.exact = false;
            } else if (v < -static_cast<long double>(largest)) {
                out.lo = -inf; out.hi = -largest; out.exact = false;
            } else {
                const T nearest = static_cast<T>(v);
                out.lo = out.hi = nearest;
                if (static_cast<long double>(nearest) < v) { out.hi = std::nextafter(nearest, inf); out.exact = false; }
                else if (static_cast<long double>(nearest) > v) { out.lo = std::nextafter(nearest, -inf); out.exact = false; }
            }
        }
        return out;
    }
}

namespace cognitive {
    // ---- comparisons and logic ------------------------------------------------
    template<typename T>
    auto tensor<T, device::kind::opencl>::compare(const tensor& a, const tensor& b, detail::cl::compare_op op,
                                                  std::string_view where) -> mask_type {
        require_same_context(a, b, where);
        mask_type out(a.context(), shape::broadcast_shapes(a.shape(), b.shape(), where), cognitive::layout::row_major);
        if (out.size_ == 0) return out;
        const shape_t a_stride = shape::broadcast_stride(a.shape(), a.stride(), out.shape(), where);
        const shape_t b_stride = shape::broadcast_stride(b.shape(), b.stride(), out.shape(), where);
        if (detail::cl::same_packing(out.shape(), a_stride, out.stride())
            && detail::cl::same_packing(out.shape(), b_stride, out.stride())) {
            detail::cl::kernel<T>(a.context(), "compare_flat", static_cast<int>(op)).run(
                out.size_, *a.data_, *b.data_, *out.data_, static_cast<cl_ulong>(a.offset()),
                static_cast<cl_ulong>(b.offset()));
            return out;
        }
        detail::cl::kernel<T>(a.context(), "compare", static_cast<int>(op)).run(
            out.size_, *a.data_, *b.data_, *out.data_, static_cast<cl_uint>(out.ndim()), pack(out.shape()),
            pack(a_stride), static_cast<cl_ulong>(a.offset()), pack(b_stride), static_cast<cl_ulong>(b.offset()));
        return out;
    }

    template<typename T>
    auto tensor<T, device::kind::opencl>::compare_value(const tensor& a, const T& s, detail::cl::compare_op op)
        -> mask_type {
        mask_type out(a.context(), a.shape(), cognitive::layout::row_major);
        if (out.size_ == 0) return out;
        if (detail::cl::same_packing(a.shape(), a.stride(), out.stride())) {
            detail::cl::kernel<T>(a.context(), "compare_scalar_flat", static_cast<int>(op)).run(
                out.size_, *a.data_, s, *out.data_, static_cast<cl_ulong>(a.offset()));
        } else {
            detail::cl::kernel<T>(a.context(), "compare_scalar", static_cast<int>(op)).run(
                out.size_, *a.data_, s, *out.data_, static_cast<cl_uint>(a.ndim()), pack(a.shape()),
                pack(a.stride()), static_cast<cl_ulong>(a.offset()));
        }
        return out;
    }

    template<typename T>
    template<class S>
    auto tensor<T, device::kind::opencl>::compare_scalar(const tensor& a, const S& s, detail::cl::compare_op op,
                                                         std::string_view where) -> mask_type {
        using cmp = detail::cl::compare_op;
        const auto at = detail::cl::bracket_of<T>(s);
        const auto constant = [&](bool value) {
            mask_type out(a.context(), a.shape(), cognitive::layout::row_major);
            out.fill(static_cast<std::uint8_t>(value));
            return out;
        };
        if (at.outside != 0) {
            const bool smaller = at.outside > 0;   // every element is below the number
            return constant(op == cmp::not_equal || (smaller ? (op == cmp::less || op == cmp::less_equal)
                                                             : (op == cmp::greater || op == cmp::greater_equal)));
        }
        T value = at.lo;
        if (!at.exact) {   // the number is strictly between `lo` and `hi`
            if (op == cmp::equal) return constant(false);
            if (op == cmp::not_equal) return constant(true);
            if (op == cmp::less || op == cmp::less_equal) op = cmp::less_equal;
            else { op = cmp::greater_equal; value = at.hi; }
        }
        static_cast<void>(where);
        return compare_value(a, value, op);
    }

    template<typename T>
    bool tensor<T, device::kind::opencl>::all() const {
        if (size_ == 0) return true;
        return (*this != T{}).min().item() != 0;
    }
    template<typename T>
    bool tensor<T, device::kind::opencl>::any() const {
        if (size_ == 0) return false;
        return (*this != T{}).max().item() != 0;
    }

#define COGNITIVE_CL_ALL_ANY(NAME, REDUCE, EMPTY)                                                   \
    template<typename T>                                                                            \
    auto tensor<T, device::kind::opencl>::NAME(std::ptrdiff_t dim, bool keepdim) const -> mask_type { \
        const std::size_t d = shape::normalize_dim(dim, ndim(), #NAME "()");                        \
        if (shape()[d] == 0) {                                                                      \
            shape_t reduced = shape();                                                              \
            if (keepdim) reduced[d] = 1;                                                            \
            else reduced.erase(reduced.begin() + static_cast<std::ptrdiff_t>(d));                   \
            mask_type out(context(), std::move(reduced), cognitive::layout::row_major);             \
            out.fill(EMPTY);                                                                        \
            return out;                                                                             \
        }                                                                                           \
        return (*this != T{}).REDUCE(dim, keepdim);                                                 \
    }
    COGNITIVE_CL_ALL_ANY(all, min, 1)
    COGNITIVE_CL_ALL_ANY(any, max, 0)
#undef COGNITIVE_CL_ALL_ANY

    template<typename T>
    template<class U>
    tensor<U, device::kind::opencl> tensor<T, device::kind::opencl>::astype() const {
        if constexpr (std::is_same_v<T, U>) {
            return copy();
        } else {
            if (requires_grad() && autograd::is_grad_enabled()) {
                log::raise<log::code::opencl_usage>(
                    "astype()", "gradients cannot cross element types; use detach().astype<U>()");
            }
            tensor<U, device::kind::opencl> out(context(), shape(), cognitive::layout::row_major);
            if (out.size_ == 0) return out;
            detail::cl::convert_kernel<T, U>(context()).run(
                out.size_, *data_, *out.data_, static_cast<cl_uint>(ndim()), pack(shape()), pack(stride()),
                static_cast<cl_ulong>(offset()));
            return out;
        }
    }

    // ---- argmax / argmin ------------------------------------------------------
    template<typename T>
    auto tensor<T, device::kind::opencl>::arg_all(detail::cl::reduce_op op, std::string_view where) const -> index_type {
        require_elements(where);
        const std::size_t groups = std::min(size_, detail::cl::reduction_width(*context()));
        index_type winners(context(), shape_t{groups}, cognitive::layout::row_major);
        index_type out(context(), shape_t{}, cognitive::layout::row_major);
        detail::cl::kernel<T>(context(), "arg_chunks", static_cast<int>(op)).run(
            groups, *data_, *winners.data_, static_cast<cl_uint>(ndim()), pack(shape()), pack(stride()),
            static_cast<cl_ulong>(offset()), static_cast<cl_ulong>(size_));
        detail::cl::kernel<T>(context(), "arg_final", static_cast<int>(op)).run(
            1, *data_, *winners.data_, *out.data_, static_cast<cl_uint>(ndim()), pack(shape()), pack(stride()),
            static_cast<cl_ulong>(offset()), static_cast<cl_ulong>(groups));
        return out;
    }

    template<typename T>
    auto tensor<T, device::kind::opencl>::arg_dim(std::ptrdiff_t dim, bool keepdim, detail::cl::reduce_op op,
                                                  std::string_view where) const -> index_type {
        const std::size_t d = shape::normalize_dim(dim, ndim(), where);
        const std::size_t extent = shape()[d];
        shape_t kept_shape = shape(), kept_stride = stride(), out_shape = shape();
        kept_shape.erase(kept_shape.begin() + static_cast<std::ptrdiff_t>(d));
        kept_stride.erase(kept_stride.begin() + static_cast<std::ptrdiff_t>(d));
        out_shape[d] = 1;
        index_type out(context(), std::move(out_shape), cognitive::layout::row_major);
        if (extent == 0 && out.size_ > 0) log::raise<log::code::reduce_empty>(where, shape_text(shape()));
        if (const std::size_t chunks = lane_chunks(out.size_, extent); chunks > 1) {
            index_type winners(context(), shape_t{out.size_ * chunks}, cognitive::layout::row_major);
            detail::cl::kernel<T>(context(), "arg_lane_chunks", static_cast<int>(op)).run(
                winners.size_, *data_, *winners.data_, static_cast<cl_uint>(kept_shape.size()), pack(kept_shape),
                pack(kept_stride), static_cast<cl_ulong>(offset()), static_cast<cl_ulong>(extent),
                static_cast<cl_ulong>(stride()[d]), static_cast<cl_ulong>(chunks));
            detail::cl::kernel<T>(context(), "arg_lanes_final", static_cast<int>(op)).run(
                out.size_, *data_, *winners.data_, *out.data_, static_cast<cl_uint>(kept_shape.size()),
                pack(kept_shape), pack(kept_stride), static_cast<cl_ulong>(offset()),
                static_cast<cl_ulong>(stride()[d]), static_cast<cl_ulong>(chunks));
        } else if (out.size_ > 0) {
            detail::cl::kernel<T>(context(), "arg_lanes", static_cast<int>(op)).run(
                out.size_, *data_, *out.data_, static_cast<cl_uint>(kept_shape.size()), pack(kept_shape),
                pack(kept_stride), static_cast<cl_ulong>(offset()), static_cast<cl_ulong>(extent),
                static_cast<cl_ulong>(stride()[d]));
        }
        return keepdim ? out : out.squeeze(static_cast<std::ptrdiff_t>(d));
    }

    // ---- norms ----------------------------------------------------------------
    template<typename T>
    auto tensor<T, device::kind::opencl>::norm_of(double p, bool by_dim, std::ptrdiff_t dim, bool keepdim,
                                                  std::string_view where) const -> tensor {
        if constexpr (std::is_floating_point_v<T>) {
            const std::size_t d = by_dim ? shape::normalize_dim(dim, ndim(), where) : 0;
            const auto axis = static_cast<std::ptrdiff_t>(d);
            const tensor x = detach();
            tensor out = [&] {
                const autograd::no_grad_guard guard;
                const auto total = [&](const tensor& t) { return by_dim ? t.sum(axis, keepdim) : t.sum(); };
                if (std::isinf(p)) {
                    const auto op = p > 0 ? detail::cl::reduce_op::max : detail::cl::reduce_op::min;
                    if (by_dim) return x.abs().reduce_dim(axis, keepdim, op, false, where);
                    require_elements(where);
                    return x.abs().reduce_all(op, 1);
                }
                if (p == 0.0) return total((x != T{}).template astype<T>());
                if (p == 1.0) return total(x.abs());
                if (p == 2.0) return total(x.square()).sqrt();
                return total(x.abs().pow(static_cast<T>(p))).pow(static_cast<T>(1.0 / p));
            }();

            if (autograd::needs_graph(*this)) {
                autograd::record(out, "Norm", std::array<const tensor*, 1>{this}, {this, &out},
                                 [x, y = out.detach(), p, by_dim, axis, keepdim](const tensor& g) {
                    using bin = detail::cl::binary_op;
                    const bool restore = by_dim && !keepdim;
                    const tensor yk = restore ? y.unsqueeze(axis) : y;
                    const tensor gk = restore ? g.unsqueeze(axis) : g;
                    const auto sign = [&] {   // 0 for a NaN, as on the CPU
                        return (x > T{}).template astype<T>() - (x < T{}).template astype<T>();
                    };
                    const auto where_norm = [&](const tensor& value) {
                        return zip(value, yk, bin::zero_where_zero, "backward()");
                    };
                    tensor slope = x;
                    if (std::isinf(p)) {
                        const tensor tie = (x.abs() == yk).template astype<T>();
                        const tensor ties = by_dim ? tie.sum(axis, true) : tie.sum();
                        slope = sign() * tie / ties;
                    } else if (p == 0.0) {
                        slope = full_on(x.context(), T{});
                    } else if (p == 1.0) {
                        slope = where_norm(sign());
                    } else if (p == 2.0) {
                        slope = where_norm(x / yk);
                    } else {
                        const T q = static_cast<T>(p - 1.0);
                        slope = where_norm(sign() * x.abs().pow(q) / yk.pow(q));
                    }
                    // `p = 0` has a single zero as slope: broadcast the product back to the input shape.
                    tensor result(x.context(), x.shape(), cognitive::layout::row_major);
                    run_unary(gk * slope, result, detail::cl::unary_op::identity);
                    return autograd::grad_list<T, device::kind::opencl>{std::move(result)};
                });
            }
            return out;
        } else {
            return *this;   // unreachable: the public functions require a floating type
        }
    }

    // ---- cat / stack ------------------------------------------------------------
    template<typename T>
    auto tensor<T, device::kind::opencl>::join(std::span<const tensor> parts, std::ptrdiff_t dim, bool stacking,
                                               std::string_view where) -> tensor {
        if (parts.empty()) log::raise<log::code::join_empty>(where);
        const tensor& first = parts.front();
        const std::size_t rank = first.ndim();
        if (!stacking && rank == 0) log::raise<log::code::join_zero_dim>(where);
        const std::size_t d = shape::normalize_dim(dim, stacking ? rank + 1 : rank, where);
        const auto axis = static_cast<std::ptrdiff_t>(d);

        const std::string rule = stacking ? std::string("in every dimension")
                                          : std::string("in every dimension except ") + std::to_string(d);
        std::vector<std::size_t> extent(parts.size(), 1);
        std::size_t joined = 0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const tensor& part = parts[i];
            require_same_context(first, part, where);
            if (part.ndim() != rank) log::raise<log::code::join_ndim>(where, i, part.ndim(), rank);
            for (std::size_t k = 0; k < rank; ++k) {
                if (part.shape()[k] != first.shape()[k] && (stacking || k != d)) {
                    log::raise<log::code::join_shape>(where, i, shape_text(part.shape()), shape_text(first.shape()), rule);
                }
            }
            if (!stacking) extent[i] = part.shape()[d];
            joined += extent[i];
        }
        shape_t out_shape = first.shape();
        if (stacking) out_shape.insert(out_shape.begin() + axis, parts.size());
        else out_shape[d] = joined;

        tensor out(first.context(), std::move(out_shape), first.layout());
        std::size_t at = 0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (out.size_ > 0 && parts[i].size() > 0) {
                tensor window = stacking ? out.select(axis, static_cast<std::ptrdiff_t>(i))
                                         : out.slice(axis, at, at + extent[i]);
                run_unary(parts[i], window, detail::cl::unary_op::identity);
            }
            at += extent[i];
        }

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(parts)) {
                std::vector<const tensor*> inputs;
                std::vector<char> needs;
                for (const tensor& part : parts) {
                    inputs.push_back(&part);
                    needs.push_back(part.requires_grad() ? 1 : 0);
                }
                autograd::record(out, stacking ? "Stack" : "Cat", std::span<const tensor* const>(inputs),
                                 [axis, d, stacking, extent = std::move(extent),
                                  needs = std::move(needs)](const tensor& grad) {
                    autograd::grad_list<T, device::kind::opencl> r;
                    std::size_t from = 0;
                    for (std::size_t i = 0; i < extent.size(); ++i) {
                        if (!needs[i]) {
                            r.emplace_back(std::nullopt);
                        } else if (stacking) {
                            r.emplace_back(grad.select(axis, static_cast<std::ptrdiff_t>(i)).copy());
                        } else if (extent[i] == 0) {
                            shape_t none = grad.shape();
                            none[d] = 0;
                            r.emplace_back(tensor(grad.context(), std::move(none), cognitive::layout::row_major));
                        } else {
                            r.emplace_back(grad.slice(axis, from, from + extent[i]).copy());
                        }
                        from += extent[i];
                    }
                    return r;
                });
            }
        }
        return out;
    }

    // ---- diag ---------------------------------------------------------------------
    template<typename T>
    auto tensor<T, device::kind::opencl>::diag(const tensor& v, std::ptrdiff_t k) -> tensor {
        if (v.ndim() == 2) return v.diagonal(k).copy();
        if (v.ndim() != 1) log::raise<log::code::diag_ndim>("diag()", shape_text(v.shape()));

        const std::size_t side = v.size() + static_cast<std::size_t>(k < 0 ? -k : k);
        tensor out(v.context(), shape_t{side, side}, cognitive::layout::row_major);
        out.fill(T{});
        if (v.size() > 0) {
            tensor window = out.diagonal(k);
            run_unary(v, window, detail::cl::unary_op::identity);
        }
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(v)) {
                autograd::record(out, "Diag", std::array<const tensor*, 1>{&v}, [k](const tensor& g) {
                    return autograd::grad_list<T, device::kind::opencl>{g.diagonal(k).copy()};
                });
            }
        }
        return out;
    }
}
#endif
