#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file pool_onednn.hpp
 * @brief Max and average pooling on oneDNN (`float` only), forward and backward.
 *
 * Only compiled when `COGNITIVE_HAS_ONEDNN` is set. Arrays are packed row-major {N, C, spatial...}.
 * Every function returns `false` when oneDNN has no implementation for the call. Max pooling in
 * training mode hands back the workspace (which element won) that its backward needs.
 */

#include <memory>
#include <string>

#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive_learn/functional/pool_plan.hpp>

namespace cognitive::backend {
#if COGNITIVE_HAS_ONEDNN
    namespace detail_pool_onednn {
        using cognitive::detail::pool_plan;
        using namespace detail_onednn;

        struct setup {
            dnnl::memory::desc src, dst;
            dims kernel, strides, dilates, pad, pad_right;
            dnnl::algorithm alg;
            std::string key;
        };

        inline setup make_setup(const pool_plan& p) {
            const auto i = [](std::size_t v) { return static_cast<std::int64_t>(v); };
            setup s;
            dims src{i(p.batch), i(p.channels)}, dst{i(p.batch), i(p.channels)};
            for (std::size_t d = 3 - p.rank; d < 3; ++d) {
                src.push_back(i(p.in[d]));
                dst.push_back(i(p.out[d]));
                s.kernel.push_back(i(p.kernel[d]));
                s.strides.push_back(i(p.stride[d]));
                s.dilates.push_back(i(p.dil[d]) - 1);   // oneDNN counts the skipped elements
                s.pad.push_back(i(p.pad[d]));
                s.pad_right.push_back(i(p.pad_right[d]));
            }
            s.src = {src, dnnl::memory::data_type::f32, packed_strides(src)};
            s.dst = {dst, dnnl::memory::data_type::f32, packed_strides(dst)};
            s.alg = p.is_max ? dnnl::algorithm::pooling_max
                    : p.count_include_pad ? dnnl::algorithm::pooling_avg_include_padding
                                          : dnnl::algorithm::pooling_avg_exclude_padding;
            s.key = "pool:" + std::to_string(static_cast<int>(s.alg)) + ':';
            for (const auto* a : {&src, &dst, &s.kernel, &s.strides, &s.dilates, &s.pad, &s.pad_right}) {
                for (auto v : *a) append(s.key, v);
            }
            return s;
        }

        inline dnnl::pooling_forward::primitive_desc forward_pd(const setup& s, dnnl::prop_kind kind) {
            return dnnl::pooling_forward::primitive_desc(engine(), kind, s.alg, s.src, s.dst, s.strides, s.kernel,
                                                         s.dilates, s.pad, s.pad_right);
        }

        /// ceil_mode cells past the explicit padding must not be counted, and oneDNN would count them.
        inline bool counts_ceil_cells(const pool_plan& p) {
            return !p.is_max && p.count_include_pad && p.pad_right != p.pad;
        }
    }

    inline bool pool_forward_onednn(const detail::pool_plan& p, const float* x, float* y, bool training,
                                    std::shared_ptr<void>& state) noexcept {
        using namespace detail_pool_onednn;
        if (counts_ceil_cells(p)) return false;
        try {
            const setup s = make_setup(p);
            const bool keep = training && p.is_max;
            const auto pd = forward_pd(s, keep ? dnnl::prop_kind::forward_training : dnnl::prop_kind::forward_inference);
            auto& prim = cached<dnnl::pooling_forward>(s.key + (keep ? "train" : "infer"),
                                                       [&] { return dnnl::pooling_forward(pd); });
            dnnl::memory src(s.src, engine(), const_cast<float*>(x));
            dnnl::memory dst(s.dst, engine(), y);
            if (keep) {
                auto ws = std::make_shared<dnnl::memory>(pd.workspace_desc(), engine());
                prim.execute(stream(), {{DNNL_ARG_SRC, src}, {DNNL_ARG_DST, dst}, {DNNL_ARG_WORKSPACE, *ws}});
                state = ws;
            } else {
                prim.execute(stream(), {{DNNL_ARG_SRC, src}, {DNNL_ARG_DST, dst}});
            }
            stream().wait();
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    inline bool pool_backward_onednn(const detail::pool_plan& p, const float* gy, float* gx,
                                     const std::shared_ptr<void>& state) noexcept {
        using namespace detail_pool_onednn;
        if (p.is_max && !state) return false;
        try {
            const setup s = make_setup(p);
            auto& prim = cached<dnnl::pooling_backward>(s.key + "bwd", [&] {
                const auto fwd = forward_pd(s, dnnl::prop_kind::forward_training);
                return dnnl::pooling_backward(dnnl::pooling_backward::primitive_desc(
                    engine(), s.alg, s.src, s.dst, s.strides, s.kernel, s.dilates, s.pad, s.pad_right, fwd));
            });
            dnnl::memory diff_dst(s.dst, engine(), const_cast<float*>(gy));
            dnnl::memory diff_src(s.src, engine(), gx);
            if (p.is_max) {
                auto& ws = *static_cast<dnnl::memory*>(state.get());
                prim.execute(stream(), {{DNNL_ARG_DIFF_DST, diff_dst}, {DNNL_ARG_DIFF_SRC, diff_src},
                                        {DNNL_ARG_WORKSPACE, ws}});
            } else {
                prim.execute(stream(), {{DNNL_ARG_DIFF_DST, diff_dst}, {DNNL_ARG_DIFF_SRC, diff_src}});
            }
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
