#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file rnn_dispatch.hpp
 * @brief Picks the kernel that runs a recurrent layer (rnn, lstm, gru).
 *
 *   native      the built-in kernels
 *   onednn      oneDNN, or an error (not compiled in / not float / no implementation)
 *   blas, eigen, lapack   an error: they have no recurrent kernel
 *   automatic   oneDNN (float, enough work), else native; never an error
 *
 * The backward pass runs on the kernel that ran the forward pass, and falls back to the native one (with an
 * info log) when oneDNN has no gradient for the sizes.
 */

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

#include <cognitive/backend/dispatch.hpp>
#include <cognitive_learn/kernel/onednn/rnn_onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive_learn/kernel/native/rnn_native.hpp>

namespace cognitive::backend {
    /// Multiply-adds from which `automatic` bothers oneDNN for a recurrent layer.
    inline constexpr std::size_t onednn_min_rnn_work = std::size_t{1} << 16;

    /// Forward of one layer. True when oneDNN ran it; `state` then holds what its backward needs (`training`).
    template<selector B, class T>
    bool run_rnn_forward(const cognitive::detail::rnn_plan& p, const T* x, const T* h0, const T* c0, const T* w,
                         const T* u, const T* bias, T* y, T* ht, T* ct, [[maybe_unused]] bool training,
                         [[maybe_unused]] std::shared_ptr<void>& state, std::string_view where) {
        if constexpr (std::same_as<B, onednn>) {
            if constexpr (!config::has_onednn) {
                detail_dispatch::not_compiled<B>(where);
            } else if constexpr (!onednn_scalar<T>) {
                detail_dispatch::unsupported<B>(where, "a recurrent layer", "the element type is not float");
            } else {
#if COGNITIVE_HAS_ONEDNN
                if (!rnn_forward_onednn(p, x, h0, c0, w, u, bias, y, ht, ct, training, state)) {
                    detail_dispatch::unsupported<B>(where, "a recurrent layer", "oneDNN has no kernel for these sizes");
                }
                note(kind::onednn);
                return true;
#endif
            }
        } else if constexpr (std::same_as<B, native> || std::same_as<B, automatic>) {
#if COGNITIVE_HAS_ONEDNN
            if constexpr (std::same_as<B, automatic> && onednn_scalar<T>) {
                if (onednn_enabled() && p.work() >= onednn_min_rnn_work) {
                    if (rnn_forward_onednn(p, x, h0, c0, w, u, bias, y, ht, ct, training, state)) {
                        note(kind::onednn);
                        return true;
                    }
                    log::info<log::code::onednn_fallback>(where, "a recurrent layer", "native kernel");
                }
            }
#endif
            cognitive::detail::rnn_forward_native(p, x, h0, c0, w, u, bias, y, ht, ct);
            note(kind::native);
        } else {
            detail_dispatch::unsupported<B>(where, "a recurrent layer", "this backend has no recurrent kernel");
        }
        return false;
    }

    template<class T>
    void run_rnn_backward(const cognitive::detail::rnn_plan& p, const T* x, const T* h0, const T* c0, const T* w,
                          const T* u, const T* bias, const T* gy, const T* ght, const T* gct, T* gx, T* gh0, T* gc0,
                          T* gw, T* gu, T* gb, [[maybe_unused]] bool used_onednn,
                          [[maybe_unused]] const std::shared_ptr<void>& state, [[maybe_unused]] std::string_view where) {
#if COGNITIVE_HAS_ONEDNN
        if constexpr (onednn_scalar<T>) {
            if (used_onednn) {
                if (rnn_backward_onednn(p, x, h0, c0, w, u, bias, gy, ght, gct, gx, gh0, gc0, gw, gu, gb, state)) {
                    note(kind::onednn);
                    return;
                }
                log::info<log::code::onednn_fallback>(where, "the recurrent gradient", "native kernel");
            }
        }
#endif
        cognitive::detail::rnn_backward_native(p, x, h0, c0, w, u, bias, gy, ght, gct, gx, gh0, gc0, gw, gu, gb);
        note(kind::native);
    }
}
