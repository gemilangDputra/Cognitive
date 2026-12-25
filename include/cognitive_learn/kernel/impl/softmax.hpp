#pragma once

/**
 * @file kernel/impl/softmax.hpp
 * @brief Implementation behind `activation::softmax`: the backend choice between the kernels.
 */

#include <concepts>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

#include <cognitive/backend/dispatch.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/native/softmax_native.hpp>
#include <cognitive_learn/kernel/onednn/softmax_onednn.hpp>
#include <cognitive_learn/module.hpp>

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
}
