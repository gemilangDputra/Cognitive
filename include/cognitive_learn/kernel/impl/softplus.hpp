#pragma once

/**
 * @file kernel/impl/softplus.hpp
 * @brief Implementation behind `activation::softplus`: the element functor and the backend choice between the kernels.
 *
 * `automatic` takes the first that can: oneDNN, then Eigen (both for large packed tensors), then the generic loop.
 */

#include <concepts>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

#include <cognitive/backend/dispatch.hpp>
#include <cognitive/backend/eigen_dispatch.hpp>      // detail::eigen_unary_apply
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed, is_flat
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/eigen/softplus_eigen.hpp>
#include <cognitive_learn/kernel/native/softplus_native.hpp>
#include <cognitive_learn/kernel/onednn/softplus_onednn.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    namespace detail {
        /// The element functor of softplus, used by the in-place form (`softplus_`) and by the Eigen dispatch.
        struct softplus {
            static constexpr const char* name = "softplus";
            template<class T> T operator()(const T& x) const { return softplus_value(x); }
#if COGNITIVE_HAS_ONEDNN
            bool onednn(const float* in, float* out, std::size_t n) const noexcept { return backend::softplus(in, out, n); }
#endif
            template<class T> void eigen([[maybe_unused]] const T* in, [[maybe_unused]] T* out, [[maybe_unused]] std::size_t n) const {
#if COGNITIVE_HAS_EIGEN
                backend::softplus_eigen(in, out, n);
#endif
            }
        };

#if COGNITIVE_HAS_ONEDNN
        /// oneDNN softplus on a float tensor; nullopt when oneDNN cannot take it.
        template<class T>
        std::optional<tensor<T>> softplus_onednn(const tensor<T>& a) {
            const tensor<T> pa = cognitive::detail::packed(a);
            tensor<T> out = tensor<T>::empty(a.shape());
            bool ok = false;
            {
                const auto in = pa.request_read();
                auto write = out.request_write();
                ok = backend::softplus(in.data() + pa.offset(), write.data(), a.size());
            }
            if (!ok) return std::nullopt;
            backend::note(backend::kind::onednn);
            return out;
        }
#endif

        /// `out = softplus(a)` on backend `B`, without autograd.
        template<backend::selector B, typename T>
        tensor<T> softplus_apply(const tensor<T>& a, std::string_view where) {
            if constexpr (std::same_as<B, backend::native>) {
                backend::note(backend::kind::native);
                return softplus_native(a);
            } else if constexpr (std::same_as<B, backend::onednn>) {
#if COGNITIVE_HAS_ONEDNN
                if constexpr (backend::onednn_scalar<T>) {
                    if (a.size() == 0) return softplus_native(a);
                    if (auto r = softplus_onednn(a)) return std::move(*r);
                    backend::detail_dispatch::unsupported<B>(where, "softplus", "oneDNN has no kernel for this tensor");
                } else {
                    backend::detail_dispatch::unsupported<B>(where, "softplus", "the element type is not float");
                }
#else
                backend::detail_dispatch::not_compiled<B>(where);
#endif
            } else if constexpr (std::same_as<B, backend::automatic>) {
#if COGNITIVE_HAS_ONEDNN
                if constexpr (backend::onednn_scalar<T>) {
                    if (backend::onednn_enabled() && a.size() >= backend::onednn_min_elements && cognitive::detail::is_flat(a)) {
                        if (auto r = softplus_onednn(a)) return std::move(*r);
                    }
                }
#endif
                if (auto r = cognitive::detail::eigen_unary_apply<false, T>(a, softplus{}, where)) return std::move(*r);
                backend::note(backend::kind::native);
                return softplus_native(a);
            } else if constexpr (std::same_as<B, backend::eigen>) {
                if (auto r = cognitive::detail::eigen_unary_apply<true, T>(a, softplus{}, where)) return std::move(*r);
                backend::note(backend::kind::native);   // an empty tensor
                return softplus_native(a);
            } else {
                // blas, lapack: neither has a softplus kernel
                backend::detail_dispatch::unsupported<B>(where, "softplus", "this backend has no softplus kernel");
            }
        }
    }
}
