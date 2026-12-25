#pragma once

/**
 * @file activation/softmax.hpp
 * @brief Softmax along one dimension: `softmax(x)_i = exp(x_i - m) / sum_j exp(x_j - m)`.
 *
 *     cognitive::learn::activation::softmax(x)                  the last dimension (default -1)
 *     cognitive::learn::activation::softmax(x, 1)               dimension 1
 *     cognitive::learn::activation::softmax<backend::onednn>(x, 1)    a named backend (strict)
 *
 * `m` is the maximum along that dimension, so large values do not overflow. The result has the
 * shape of `x` and sums to 1 along the dimension.
 *
 * Element type: a fractional number (same rule as `sqrt`). `float`, `double` and `long double`
 * use the standard functions, any other fractional type computes through `long double`.
 * Backends: oneDNN (softmax_forward) runs it on large packed `float` tensors under `automatic`,
 * the generic loop otherwise; `backend::native` is the generic loop. An explicit `backend::eigen`,
 * `blas` or `lapack` reports an error because those backends have no softmax kernel here.
 * Gradient: y * (g - sum(g * y)) along the dimension (y the output, g the incoming gradient).
 */

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include <cognitive_learn/kernel/native/softmax_native.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive/ops/reduce.hpp>           // sum(dim, keepdim)
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/geometry/validate.hpp>       // shape::normalize_dim
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/kernel/onednn/softmax_onednn.hpp>

namespace cognitive::learn::activation {
    namespace detail {

#if COGNITIVE_HAS_ONEDNN
        /// oneDNN softmax on a float tensor; nullopt when oneDNN cannot take it.
        template<class T>
        std::optional<tensor<T>> softmax_onednn(const tensor<T>& a, std::size_t d) {
            const tensor<T> pa = cognitive::detail::packed(a);
            tensor<T> out = tensor<T>::empty(a.shape());
            bool ok = false;
            {
                const auto in = pa.request_read();
                auto write = out.request_write();
                ok = backend::softmax(in.data() + pa.offset(), write.data(), a.shape(), d);
            }
            if (!ok) return std::nullopt;
            backend::note(backend::kind::onednn);
            return out;
        }
#endif

        /// `out = softmax(a)` along `d` on backend `B`, without autograd.
        template<backend::selector B, typename T>
        tensor<T> softmax_apply(const tensor<T>& a, std::size_t d, std::string_view where) {
            if constexpr (std::same_as<B, backend::native>) {
                backend::note(backend::kind::native);
                return softmax_native(a, d);
            } else if constexpr (std::same_as<B, backend::onednn>) {
#if COGNITIVE_HAS_ONEDNN
                if constexpr (backend::onednn_scalar<T>) {
                    if (a.size() == 0) return softmax_native(a, d);
                    if (auto r = softmax_onednn(a, d)) return std::move(*r);
                    backend::detail_dispatch::unsupported<B>(where, "softmax", "oneDNN has no kernel for this tensor");
                } else {
                    backend::detail_dispatch::unsupported<B>(where, "softmax", "the element type is not float");
                }
#else
                backend::detail_dispatch::not_compiled<B>(where);
#endif
            } else if constexpr (std::same_as<B, backend::automatic>) {
#if COGNITIVE_HAS_ONEDNN
                if constexpr (backend::onednn_scalar<T>) {
                    if (backend::onednn_enabled() && a.size() >= backend::onednn_min_elements) {
                        if (auto r = softmax_onednn(a, d)) return std::move(*r);
                    }
                }
#endif
                backend::note(backend::kind::native);
                return softmax_native(a, d);
            } else {
                // blas, eigen, lapack: none of them has a softmax kernel
                backend::detail_dispatch::unsupported<B>(where, "softmax", "this backend has no softmax kernel");
            }
        }
    }

    /// Softmax along dimension `dim` (negative counts from the end, default: the last one). The
    /// result has the same shape as `a` and sums to 1 along `dim`. oneDNN (softmax_forward) runs it
    /// on large packed `float` tensors under `automatic`; the explicit `<backend::onednn>` form
    /// reports an error when oneDNN cannot take the tensor.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> softmax(const tensor<T>& a, std::ptrdiff_t dim = -1) {
        const std::size_t d = shape::normalize_dim(dim, a.ndim(), "softmax()");
        tensor<T> out = detail::softmax_apply<B>(a, d, "softmax()");

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Softmax", std::array{&a}, {&out}, [y = out.detach(), d](const tensor<T>& g) {
                    autograd::grad_list<T> r;
                    r.emplace_back(y * (g - (g * y).sum(static_cast<std::ptrdiff_t>(d), true)));
                    return r;
                });
            }
        }
        return out;
    }
}
