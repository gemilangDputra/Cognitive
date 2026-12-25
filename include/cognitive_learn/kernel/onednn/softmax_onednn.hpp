#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file kernel/onednn/softmax_onednn.hpp
 * @brief oneDNN softmax kernel, used by `activation::softmax`. Built on the helpers of `cognitive/kernel/onednn/onednn.hpp`.
 */

#include <cstddef>
#include <cstdint>
#include <new>
#include <string>

#include <cognitive/kernel/onednn/onednn.hpp>

#if COGNITIVE_HAS_ONEDNN
namespace cognitive::backend {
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
}
#endif
