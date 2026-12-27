#pragma once

/**
 * @file kernel/opencl/pool.hpp
 * @brief Max and average pooling on OpenCL tensors.
 */

#include <cognitive_learn/kernel/opencl/conv.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive_learn/functional/pool_plan.hpp>
#include <cognitive_learn/kernel/impl/pooling.hpp>   // make_pool_plan

#include <cstdint>

namespace cognitive::learn::cl_ops {
    template<std::size_t D, backend::selector B, class T>
    tensor<T, device::kind::opencl> pool_nd(const tensor<T, device::kind::opencl>& input, const pool_options<D>& opt,
                                            bool is_max, std::string_view where) {
        using G = tensor<T, device::kind::opencl>;
        using L = tensor<std::conditional_t<std::is_void_v<T>, T, std::int64_t>, device::kind::opencl>;
        if constexpr (!std::same_as<B, backend::automatic>) {
            backend::detail_dispatch::unsupported<B>(where, "pooling", "OpenCL tensors take backend::automatic only");
        }
        const bool batched = input.ndim() == D + 2;
        if (!batched && input.ndim() != D + 1) log::raise<log::code::pool_input_rank>(where, D + 1, D + 2, input.ndim());
        const G x = batched ? input : input.unsqueeze(0);
        shape_t out_shape;
        const auto p = cognitive::detail::make_pool_plan<D>(x.shape(), opt, is_max, where, out_shape);

        const G px = x.packed();
        G out = G::empty_on(px.context(), out_shape);
        L best = L::empty_on(px.context(), shape_t{is_max ? out.size() : 1});
        const cl_uint max_flag = is_max ? 1 : 0, include = p.count_include_pad ? 1 : 0;
        if (out.size() != 0) {
            kernel<T>(out.context(), "pool.cl", "pool_forward").run(out.size(), px.cl_buffer(), out.cl_buffer(),
                best.cl_buffer(), max_flag, four(p.in), four(p.kernel), four(p.out), four(p.stride), four(p.pad),
                four(p.dil), include);
        }
        if (autograd::needs_graph(x)) {
            autograd::record(out, "Pool", std::array<const G*, 1>{&x},
                [shape = x.shape(), p, best, max_flag, include](const G& g) {
                    const G pg = g.packed();
                    G gx = G::empty_on(pg.context(), shape);
                    if (gx.size() != 0) {
                        if (pg.size() == 0) gx.fill(T{});
                        else kernel<T>(gx.context(), "pool.cl", "pool_backward").run(gx.size(), pg.cl_buffer(),
                            best.cl_buffer(), gx.cl_buffer(), max_flag, four(p.in), four(p.kernel), four(p.out),
                            four(p.stride), four(p.pad), four(p.dil), include);
                    }
                    autograd::grad_list<T, device::kind::opencl> r;
                    r.emplace_back(std::move(gx));
                    return r;
                });
        }
        return batched ? out : out.squeeze(0);
    }
}

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> max_pool1d(const tensor<T, device::kind::opencl>& x, const pool_options<1>& options = {}) {
        return learn::cl_ops::pool_nd<1, B>(x, options, true, "max_pool1d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> max_pool2d(const tensor<T, device::kind::opencl>& x, const pool_options<2>& options = {}) {
        return learn::cl_ops::pool_nd<2, B>(x, options, true, "max_pool2d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> max_pool3d(const tensor<T, device::kind::opencl>& x, const pool_options<3>& options = {}) {
        return learn::cl_ops::pool_nd<3, B>(x, options, true, "max_pool3d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> avg_pool1d(const tensor<T, device::kind::opencl>& x, const pool_options<1>& options = {}) {
        return learn::cl_ops::pool_nd<1, B>(x, options, false, "avg_pool1d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> avg_pool2d(const tensor<T, device::kind::opencl>& x, const pool_options<2>& options = {}) {
        return learn::cl_ops::pool_nd<2, B>(x, options, false, "avg_pool2d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> avg_pool3d(const tensor<T, device::kind::opencl>& x, const pool_options<3>& options = {}) {
        return learn::cl_ops::pool_nd<3, B>(x, options, false, "avg_pool3d()");
    }
}
#endif
