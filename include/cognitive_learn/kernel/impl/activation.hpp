#pragma once

/**
 * @file kernel/impl/activation.hpp
 * @brief The element functors of relu, sigmoid and gelu, with their accelerator kernels.
 *
 * The core knows none of these operations. Each functor carries the formula (the generic loop) and, where a
 * library has it, its own `onednn()` / `eigen()` kernel, which the core's dispatchers call
 * (see cognitive/kernel/native/functors.hpp). Softplus has its own files: kernel/impl/softplus.hpp.
 */

#include <cmath>
#include <cstddef>
#include <type_traits>

#include <cognitive/kernel/eigen/eigen.hpp>           // Eigen maps
#include <cognitive/kernel/native/unary_extra.hpp>    // functor::detail_extra::apply
#include <cognitive/kernel/onednn/onednn.hpp>         // eltwise(dnnl::algorithm, ...)
#include <cognitive/properties/numeric_traits.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation::detail {
    /// `max(x, 0)`. NaN propagates, like the other element-wise functors.
    struct relu {
        static constexpr const char* name = "relu";
        template<class T> T operator()(const T& x) const {
            if (cognitive::properties::is_nan(x)) return x;
            return T{} < x ? x : T{};
        }
#if COGNITIVE_HAS_ONEDNN
        bool onednn(const float* in, float* out, std::size_t n) const noexcept {
            return backend::eltwise(dnnl::algorithm::eltwise_relu, in, out, n);
        }
#endif
        template<class T> void eigen([[maybe_unused]] const T* in, [[maybe_unused]] T* out, [[maybe_unused]] std::size_t n) const {
#if COGNITIVE_HAS_EIGEN
            using namespace backend::detail_eigen;
            in_array<T> x(in, count(n));
            out_array<T> o(out, count(n));
            o = (x != x).select(x, x.max(T{}));
#endif
        }
    };

    /// `1 / (1 + exp(-x))`, computed so that a large |x| does not overflow.
    struct sigmoid {
        static constexpr const char* name = "sigmoid";
        template<class T> T operator()(const T& x) const {
            return cognitive::functor::detail_extra::apply(x, [](const auto& v) {
                using F = std::remove_cvref_t<decltype(v)>;
                if (v >= F{0}) return F{1} / (F{1} + std::exp(-v));
                const F e = std::exp(v);                                   // never overflows; NaN stays NaN
                return e / (F{1} + e);
            });
        }
#if COGNITIVE_HAS_ONEDNN
        bool onednn(const float* in, float* out, std::size_t n) const noexcept {
            return backend::eltwise(dnnl::algorithm::eltwise_logistic, in, out, n);
        }
#endif
        template<class T> void eigen([[maybe_unused]] const T* in, [[maybe_unused]] T* out, [[maybe_unused]] std::size_t n) const {
#if COGNITIVE_HAS_EIGEN
            using namespace backend::detail_eigen;
            in_array<T> x(in, count(n));
            out_array<T> o(out, count(n));
            o = x.logistic();
#endif
        }
    };

    /// Exact GELU, `0.5 x (1 + erf(x / sqrt 2))`. No Eigen kernel: Eigen has no erf in its core.
    struct gelu {
        static constexpr const char* name = "gelu";
        template<class T> T operator()(const T& x) const {
            return cognitive::functor::detail_extra::apply(x, [](const auto& v) {
                using F = std::remove_cvref_t<decltype(v)>;
                return F{1} / F{2} * v * (F{1} + std::erf(v / std::sqrt(F{2})));
            });
        }
#if COGNITIVE_HAS_ONEDNN
        bool onednn(const float* in, float* out, std::size_t n) const noexcept {
            return backend::eltwise(dnnl::algorithm::eltwise_gelu_erf, in, out, n);
        }
#endif
    };
}
