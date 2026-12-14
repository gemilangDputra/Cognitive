#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>

#include <cognitive/backend/algorithms.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/core/definition.hpp>
#include <cognitive/detail/iterate.hpp>
#include <cognitive/ops/matmul_plan.hpp>

#if COGNITIVE_HAS_ONEDNN
#include <dnnl.hpp>
#endif

/**
 * @file onednn.hpp
 * @brief The oneDNN backend (`float` only): matmul, binary and eltwise primitives.
 *
 * Only compiled when `COGNITIVE_HAS_ONEDNN` is set. Like the BLAS backend it
 * never copies: oneDNN memory descriptors take arbitrary strides, so a
 * transpose or a slice goes in as it is. Every function returns `false` (and
 * leaves the output alone) when oneDNN cannot take the call, whether because
 * of a stride pattern (stride 0 on a real dimension) or because the library
 * has no implementation for it, and the caller picks another kernel.
 *
 * Primitives are created once per (operation, shape, strides) and cached per
 * thread, so repeated calls with the same shapes only pay for execution.
 */

namespace cognitive::backend {
    template<class T>
    concept onednn_scalar = std::same_as<T, float>;

#if COGNITIVE_HAS_ONEDNN
    namespace detail_onednn {
        using dims = dnnl::memory::dims;

        inline dnnl::engine& engine() {
            static dnnl::engine e(dnnl::engine::kind::cpu, 0);
            return e;
        }
        /// One stream per thread: a stream is not meant to be shared by concurrent submitters.
        inline dnnl::stream& stream() {
            thread_local dnnl::stream s(engine());
            return s;
        }

        /// Per-thread primitive cache (bounded: it is cleared when it grows too much).
        template<class Primitive, class Make>
        Primitive& cached(const std::string& key, Make&& make) {
            thread_local std::unordered_map<std::string, Primitive> cache;
            auto it = cache.find(key);
            if (it == cache.end()) {
                if (cache.size() >= 512) cache.clear();
                it = cache.emplace(key, make()).first;
            }
            return it->second;
        }

        inline dnnl::algorithm algorithm_of(binary_alg a) {
            switch (a) {
                case binary_alg::add: return dnnl::algorithm::binary_add;
                case binary_alg::sub: return dnnl::algorithm::binary_sub;
                case binary_alg::mul: return dnnl::algorithm::binary_mul;
                case binary_alg::div: return dnnl::algorithm::binary_div;
                case binary_alg::max: return dnnl::algorithm::binary_max;
                default:              return dnnl::algorithm::binary_min;
            }
        }
        inline dnnl::algorithm algorithm_of(unary_alg a) {
            switch (a) {
                case unary_alg::abs:    return dnnl::algorithm::eltwise_abs;
                case unary_alg::sqrt:   return dnnl::algorithm::eltwise_sqrt;
                case unary_alg::exp:    return dnnl::algorithm::eltwise_exp;
                case unary_alg::log:    return dnnl::algorithm::eltwise_log;
                case unary_alg::square: return dnnl::algorithm::eltwise_square;
                case unary_alg::relu:     return dnnl::algorithm::eltwise_relu;
                case unary_alg::tanh:     return dnnl::algorithm::eltwise_tanh;
                case unary_alg::logistic: return dnnl::algorithm::eltwise_logistic;
                case unary_alg::gelu_erf: return dnnl::algorithm::eltwise_gelu_erf;
                default:                  return dnnl::algorithm::eltwise_clip_v2;
            }
        }

        inline void append(std::string& key, std::int64_t v) { key += std::to_string(v); key += ','; }

        /// Strides of a packed row-major array of these dimensions.
        inline dims packed_strides(const dims& d) {
            dims s(d.size(), 1);
            for (std::size_t i = d.size(); i-- > 1;) s[i - 1] = s[i] * std::max<std::int64_t>(d[i], 1);
            return s;
        }

        /// `shape` left-padded with ones to `rank` entries (a 0-d shape becomes {1}).
        inline dims padded(const shape_t& shape, std::size_t rank) {
            dims d(std::max<std::size_t>(rank, 1), 1);
            for (std::size_t i = 0; i < shape.size(); ++i) d[d.size() - shape.size() + i] = static_cast<std::int64_t>(shape[i]);
            return d;
        }

        /// One matrix dimension pair as oneDNN strides, or nullopt for a stride oneDNN cannot take.
        inline std::optional<std::pair<std::int64_t, std::int64_t>>
        matrix_strides(std::size_t rows, std::size_t cols, std::size_t rs, std::size_t cs) {
            if ((rows > 1 && rs == 0) || (cols > 1 && cs == 0)) return std::nullopt;
            if (cols == 1) cs = 1;                                   // stride of a size-1 dimension is free
            if (rows == 1) rs = std::max<std::size_t>(cols * cs, 1);
            return std::make_pair(static_cast<std::int64_t>(rs), static_cast<std::int64_t>(cs));
        }
    }

    /// Whole product (every batch) with a oneDNN matmul primitive.
    inline bool matmul_batches(const detail::matmul_plan& p, const float* a, const float* b, float* out) noexcept {
        using namespace detail_onednn;
        if (p.K == 0) return false;   // empty inner dimension: native writes the zeros
        try {
            const auto sa = matrix_strides(p.M, p.K, p.a_row, p.a_col);
            const auto sb = matrix_strides(p.K, p.N, p.b_row, p.b_col);
            if (!sa || !sb) return false;
            const auto M = static_cast<std::int64_t>(p.M), N = static_cast<std::int64_t>(p.N),
                       K = static_cast<std::int64_t>(p.K);
            using tag = dnnl::memory::data_type;
            const dnnl::memory::desc a_md({M, K}, tag::f32, {sa->first, sa->second});
            const dnnl::memory::desc b_md({K, N}, tag::f32, {sb->first, sb->second});
            const dnnl::memory::desc c_md({M, N}, tag::f32, {N, 1});

            std::string key = "matmul:";
            for (std::int64_t v : {M, N, K, sa->first, sa->second, sb->first, sb->second}) append(key, v);
            auto& prim = cached<dnnl::matmul>(key, [&] {
                return dnnl::matmul(dnnl::matmul::primitive_desc(engine(), a_md, b_md, c_md));
            });

            dnnl::memory am(a_md, engine(), const_cast<float*>(a));
            dnnl::memory bm(b_md, engine(), const_cast<float*>(b));
            dnnl::memory cm(c_md, engine(), out);
            detail::for_each_offset(p.batch,
                [&](std::size_t ba, std::size_t bb, std::size_t bo) {
                    am.set_data_handle(const_cast<float*>(a + ba));
                    bm.set_data_handle(const_cast<float*>(b + bb));
                    cm.set_data_handle(out + bo);
                    prim.execute(stream(), {{DNNL_ARG_SRC, am}, {DNNL_ARG_WEIGHTS, bm}, {DNNL_ARG_DST, cm}});
                    stream().wait();
                },
                detail::operand{&p.a_batch_stride, 0}, detail::operand{&p.b_batch_stride, 0},
                detail::operand{&p.out_batch_stride, 0});
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    /**
     * @brief `out = op(a, b)` for packed row-major operands that broadcast to `out_shape`.
     *
     * `a` and `b` are packed with their *own* shapes; a dimension of size 1 (or a
     * missing leading one) repeats. oneDNN's binary primitive takes the broadcast
     * on its second operand; when only the first one broadcasts the call is
     * reported as unsupported unless `commutative`, in which case the operands swap.
     */
    inline bool binary(binary_alg alg, bool commutative, const float* a, const shape_t& a_shape, const float* b,
                       const shape_t& b_shape, float* out, const shape_t& out_shape) noexcept {
        using namespace detail_onednn;
        if (alg == binary_alg::none || out_shape.size() > DNNL_MAX_NDIMS) return false;
        try {
            const std::size_t rank = out_shape.size();
            dims da = padded(a_shape, rank), db = padded(b_shape, rank);
            const dims dd = padded(out_shape, rank);
            if (da != dd) {                                    // a broadcasts: only b may
                if (!commutative || db != dd) return false;
                std::swap(a, b);
                std::swap(da, db);
            }
            using tag = dnnl::memory::data_type;
            const dnnl::memory::desc a_md(da, tag::f32, packed_strides(da));
            const dnnl::memory::desc b_md(db, tag::f32, packed_strides(db));
            const dnnl::memory::desc d_md(dd, tag::f32, packed_strides(dd));

            std::string key = std::string("binary:") + std::to_string(static_cast<int>(alg)) + ':';
            for (auto v : db) append(key, v);
            key += '/';
            for (auto v : dd) append(key, v);
            auto& prim = cached<dnnl::binary>(key, [&] {
                return dnnl::binary(dnnl::binary::primitive_desc(engine(), algorithm_of(alg), a_md, b_md, d_md));
            });
            dnnl::memory am(a_md, engine(), const_cast<float*>(a));
            dnnl::memory bm(b_md, engine(), const_cast<float*>(b));
            dnnl::memory dm(d_md, engine(), out);
            prim.execute(stream(), {{DNNL_ARG_SRC_0, am}, {DNNL_ARG_SRC_1, bm}, {DNNL_ARG_DST, dm}});
            stream().wait();
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    /// `out = softmax(in)` along `axis` of a packed row-major float array of shape `shape` (stable form).
    inline bool softmax(const float* in, float* out, const shape_t& shape, std::size_t axis) noexcept {
        using namespace detail_onednn;
        if (shape.empty() || axis >= shape.size() || shape.size() > DNNL_MAX_NDIMS) return false;
        try {
            dims d;
            d.reserve(shape.size());
            for (std::size_t s : shape) d.push_back(static_cast<std::int64_t>(s));
            const dnnl::memory::desc md(d, dnnl::memory::data_type::f32, packed_strides(d));
            std::string key = "softmax:";
            for (std::int64_t v : d) append(key, v);
            append(key, static_cast<std::int64_t>(axis));
            auto& prim = cached<dnnl::softmax_forward>(key, [&] {
                return dnnl::softmax_forward(dnnl::softmax_forward::primitive_desc(
                    engine(), dnnl::prop_kind::forward_inference, dnnl::algorithm::softmax_accurate, md, md,
                    static_cast<int>(axis)));
            });
            dnnl::memory sm(md, engine(), const_cast<float*>(in));
            dnnl::memory dm(md, engine(), out);
            prim.execute(stream(), {{DNNL_ARG_SRC, sm}, {DNNL_ARG_DST, dm}});
            stream().wait();
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    /// `out[i] = op(in[i])` for `n` packed elements (`alpha`/`beta`: the bounds of `clip`).
    inline bool eltwise(unary_alg alg, const float* in, float* out, std::size_t n, float alpha = 0,
                        float beta = 0) noexcept {
        using namespace detail_onednn;
        if (alg == unary_alg::none || n == 0) return false;
        try {
            const dnnl::memory::desc md({static_cast<std::int64_t>(n)}, dnnl::memory::data_type::f32, {1});
            std::string key = std::string("eltwise:") + std::to_string(static_cast<int>(alg)) + ':';
            append(key, static_cast<std::int64_t>(n));
            std::uint32_t abits, bbits;
            std::memcpy(&abits, &alpha, sizeof abits);
            std::memcpy(&bbits, &beta, sizeof bbits);
            append(key, abits);
            append(key, bbits);
            auto& prim = cached<dnnl::eltwise_forward>(key, [&] {
                return dnnl::eltwise_forward(dnnl::eltwise_forward::primitive_desc(
                    engine(), dnnl::prop_kind::forward_inference, algorithm_of(alg), md, md, alpha, beta));
            });
            dnnl::memory sm(md, engine(), const_cast<float*>(in));
            dnnl::memory dm(md, engine(), out);
            prim.execute(stream(), {{DNNL_ARG_SRC, sm}, {DNNL_ARG_DST, dm}});
            stream().wait();
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
#endif
}
