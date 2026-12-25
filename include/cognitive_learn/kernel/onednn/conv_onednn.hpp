#pragma once

#include <cognitive_learn/module.hpp>

#include <cstddef>
#include <string>
#include <vector>

#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive_learn/functional/conv_plan.hpp>

/**
 * @file conv_onednn.hpp
 * @brief Convolution on oneDNN (`float` only): forward, backward data and backward weights.
 *
 * Only compiled when `COGNITIVE_HAS_ONEDNN` is set. The primitives are created with `format_tag::any`, so
 * oneDNN picks its fastest memory format; the packed row-major operands are reordered to it and back when
 * that differs (for small problems it often does not). Primitives are cached per thread per shape.
 * Every function returns `false` (outputs untouched or partial) when oneDNN has no implementation for the
 * call, and the caller picks another kernel.
 */

namespace cognitive::backend {
#if COGNITIVE_HAS_ONEDNN
    namespace detail_conv_onednn {
        using cognitive::detail::conv_plan;
        using namespace detail_onednn;

        struct shapes {
            dims src, wei, dst, bias, strides, dilates, pad;
        };

        inline shapes make_shapes(const conv_plan& p) {
            shapes s;
            const auto i = [](std::size_t v) { return static_cast<std::int64_t>(v); };
            s.src = {i(p.batch), i(p.cin)};
            s.dst = {i(p.batch), i(p.cout)};
            if (p.groups > 1) s.wei = {i(p.groups), i(p.cout_g), i(p.cin_g)};
            else s.wei = {i(p.cout), i(p.cin_g)};
            for (std::size_t d = 3 - p.rank; d < 3; ++d) {
                s.src.push_back(i(p.in[d]));
                s.dst.push_back(i(p.out[d]));
                s.wei.push_back(i(p.kernel[d]));
                s.strides.push_back(i(p.stride[d]));
                s.dilates.push_back(i(p.dil[d]) - 1);   // oneDNN counts the skipped elements
                s.pad.push_back(i(p.pad[d]));
            }
            s.bias = {i(p.cout)};
            return s;
        }

        inline std::string key_of(const char* name, const conv_plan& p) {
            std::string key = name;
            for (std::size_t v : {p.rank, p.batch, p.cin, p.cout, p.groups}) append(key, static_cast<std::int64_t>(v));
            for (const auto* a : {&p.in, &p.kernel, &p.stride, &p.pad, &p.dil}) {
                for (std::size_t v : *a) append(key, static_cast<std::int64_t>(v));
            }
            return key;
        }

        using tag = dnnl::memory::format_tag;
        using dt = dnnl::memory::data_type;

        struct descs {
            dnnl::memory::desc src, wei, dst, bias;   // `any` formats, for the primitive descriptors
            dnnl::memory::desc usrc, uwei, udst;      // packed row-major, as the caller's arrays are
        };

        inline descs make_descs(const shapes& s) {
            descs d;
            d.src = {s.src, dt::f32, tag::any};
            d.wei = {s.wei, dt::f32, tag::any};
            d.dst = {s.dst, dt::f32, tag::any};
            d.bias = {s.bias, dt::f32, tag::x};
            d.usrc = {s.src, dt::f32, packed_strides(s.src)};
            d.uwei = {s.wei, dt::f32, packed_strides(s.wei)};
            d.udst = {s.dst, dt::f32, packed_strides(s.dst)};
            return d;
        }

        inline dnnl::convolution_forward::primitive_desc forward_pd(const shapes& s, const descs& d,
                                                                    dnnl::prop_kind kind) {
            return dnnl::convolution_forward::primitive_desc(engine(), kind, dnnl::algorithm::convolution_direct,
                                                             d.src, d.wei, d.bias, d.dst, s.strides, s.dilates,
                                                             s.pad, s.pad);
        }

        /// `user` in the format `want`: itself when it already is, else a reordered copy.
        inline dnnl::memory in_format(dnnl::memory& user, const dnnl::memory::desc& want) {
            if (user.get_desc() == want) return user;
            dnnl::memory m(want, engine());
            dnnl::reorder(user, m).execute(stream(), user, m);
            return m;
        }

        struct forward_set {
            dnnl::convolution_forward::primitive_desc pd;
            dnnl::convolution_forward prim;
        };
        struct data_set {
            dnnl::convolution_backward_data::primitive_desc pd;
            dnnl::convolution_backward_data prim;
        };
        struct weight_set {
            dnnl::convolution_backward_weights::primitive_desc pd;
            dnnl::convolution_backward_weights prim;
        };
    }

    inline bool conv_forward_onednn(const detail::conv_plan& p, const float* x, const float* w, const float* b,
                             float* y) noexcept {
        using namespace detail_conv_onednn;
        if (p.cin_g == 0 || p.cout == 0 || p.batch == 0) return false;
        try {
            const shapes s = make_shapes(p);
            const descs d = make_descs(s);
            auto& set = cached<forward_set>(key_of("conv_fwd:", p), [&] {
                auto pd = forward_pd(s, d, dnnl::prop_kind::forward_inference);
                return forward_set{pd, dnnl::convolution_forward(pd)};
            });
            std::vector<float> zeros;
            if (!b) zeros.assign(p.cout, 0.0f);

            dnnl::memory src(d.usrc, engine(), const_cast<float*>(x));
            dnnl::memory wei(d.uwei, engine(), const_cast<float*>(w));
            dnnl::memory dst(d.udst, engine(), y);
            dnnl::memory bias(d.bias, engine(), b ? const_cast<float*>(b) : zeros.data());

            dnnl::memory src_f = in_format(src, set.pd.src_desc());
            dnnl::memory wei_f = in_format(wei, set.pd.weights_desc());
            const bool plain_dst = dst.get_desc() == set.pd.dst_desc();
            dnnl::memory dst_f = plain_dst ? dst : dnnl::memory(set.pd.dst_desc(), engine());

            set.prim.execute(stream(), {{DNNL_ARG_SRC, src_f}, {DNNL_ARG_WEIGHTS, wei_f}, {DNNL_ARG_BIAS, bias},
                                        {DNNL_ARG_DST, dst_f}});
            if (!plain_dst) dnnl::reorder(dst_f, dst).execute(stream(), dst_f, dst);
            stream().wait();
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    inline bool conv_backward_data_onednn(const detail::conv_plan& p, const float* w, const float* gy, float* gx) noexcept {
        using namespace detail_conv_onednn;
        if (p.cin_g == 0 || p.cout == 0 || p.batch == 0) return false;
        try {
            const shapes s = make_shapes(p);
            const descs d = make_descs(s);
            auto& set = cached<data_set>(key_of("conv_bwd_data:", p), [&] {
                const auto fwd = forward_pd(s, d, dnnl::prop_kind::forward_training);
                dnnl::convolution_backward_data::primitive_desc pd(engine(), dnnl::algorithm::convolution_direct,
                                                                   d.src, d.wei, d.dst, s.strides, s.dilates,
                                                                   s.pad, s.pad, fwd);
                return data_set{pd, dnnl::convolution_backward_data(pd)};
            });
            dnnl::memory wei(d.uwei, engine(), const_cast<float*>(w));
            dnnl::memory diff_dst(d.udst, engine(), const_cast<float*>(gy));
            dnnl::memory diff_src(d.usrc, engine(), gx);

            dnnl::memory wei_f = in_format(wei, set.pd.weights_desc());
            dnnl::memory dst_f = in_format(diff_dst, set.pd.diff_dst_desc());
            const bool plain = diff_src.get_desc() == set.pd.diff_src_desc();
            dnnl::memory src_f = plain ? diff_src : dnnl::memory(set.pd.diff_src_desc(), engine());

            set.prim.execute(stream(), {{DNNL_ARG_WEIGHTS, wei_f}, {DNNL_ARG_DIFF_DST, dst_f},
                                        {DNNL_ARG_DIFF_SRC, src_f}});
            if (!plain) dnnl::reorder(src_f, diff_src).execute(stream(), src_f, diff_src);
            stream().wait();
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    inline bool conv_backward_weight_onednn(const detail::conv_plan& p, const float* x, const float* gy, float* gw,
                                     float* gb) noexcept {
        using namespace detail_conv_onednn;
        if (p.cin_g == 0 || p.cout == 0 || p.batch == 0) return false;
        try {
            const shapes s = make_shapes(p);
            const descs d = make_descs(s);
            auto& set = cached<weight_set>(key_of("conv_bwd_weight:", p), [&] {
                const auto fwd = forward_pd(s, d, dnnl::prop_kind::forward_training);
                dnnl::convolution_backward_weights::primitive_desc pd(engine(), dnnl::algorithm::convolution_direct,
                                                                      d.src, d.wei, d.bias, d.dst, s.strides,
                                                                      s.dilates, s.pad, s.pad, fwd);
                return weight_set{pd, dnnl::convolution_backward_weights(pd)};
            });
            std::vector<float> scratch;
            if (!gb) scratch.assign(p.cout, 0.0f);

            dnnl::memory src(d.usrc, engine(), const_cast<float*>(x));
            dnnl::memory diff_dst(d.udst, engine(), const_cast<float*>(gy));
            dnnl::memory diff_wei(d.uwei, engine(), gw);
            dnnl::memory diff_bias(d.bias, engine(), gb ? gb : scratch.data());

            dnnl::memory src_f = in_format(src, set.pd.src_desc());
            dnnl::memory dst_f = in_format(diff_dst, set.pd.diff_dst_desc());
            const bool plain = diff_wei.get_desc() == set.pd.diff_weights_desc();
            dnnl::memory wei_f = plain ? diff_wei : dnnl::memory(set.pd.diff_weights_desc(), engine());

            set.prim.execute(stream(), {{DNNL_ARG_SRC, src_f}, {DNNL_ARG_DIFF_DST, dst_f},
                                        {DNNL_ARG_DIFF_WEIGHTS, wei_f}, {DNNL_ARG_DIFF_BIAS, diff_bias}});
            if (!plain) dnnl::reorder(wei_f, diff_wei).execute(stream(), wei_f, diff_wei);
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
