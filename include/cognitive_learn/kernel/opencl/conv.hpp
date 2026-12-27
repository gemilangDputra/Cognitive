#pragma once

/**
 * @file kernel/opencl/conv.hpp
 * @brief Convolution and transposed convolution on OpenCL tensors.
 * Only `backend::automatic` is accepted: the other selectors name CPU libraries.
 */

#include <cognitive_learn/kernel/opencl/opencl.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>
#include <cognitive_learn/functional/conv_plan.hpp>
#include <cognitive_learn/functional/conv_transpose_plan.hpp>

#include <array>
#include <concepts>
#include <span>
#include <string_view>
#include <vector>

namespace cognitive::learn::cl_ops {
    inline cl_ulong4 four(std::size_t a, std::size_t b, std::size_t c, std::size_t d = 0) {
        cl_ulong4 v{};
        v.s[0] = a; v.s[1] = b; v.s[2] = c; v.s[3] = d;
        return v;
    }
    inline cl_ulong4 four(const std::array<std::size_t, 3>& a) { return four(a[0], a[1], a[2]); }

    /// Runs `name` with the two operands, the result, any leading numbers and the geometry of `p`.
    template<class T, class... Extra>
    void run_conv(const char* name, const tensor<T, device::kind::opencl>& a, const tensor<T, device::kind::opencl>& b,
                  tensor<T, device::kind::opencl>& out, const cognitive::detail::conv_plan& p, const Extra&... extra) {
        if (out.size() == 0) return;
        if (a.size() == 0 || b.size() == 0) { out.fill(T{}); return; }
        kernel<T>(out.context(), "conv.cl", name).run(out.size(), a.cl_buffer(), b.cl_buffer(), out.cl_buffer(),
            extra..., four(p.in), four(p.kernel), four(p.out), four(p.stride), four(p.pad), four(p.dil),
            four(p.cin, p.cout, p.cin_g, p.cout_g));
    }

    /// Gradient of the input, also the forward pass of a transposed convolution. `w`, `gy` are packed.
    template<class T>
    tensor<T, device::kind::opencl> conv_data(const tensor<T, device::kind::opencl>& w,
                                              const tensor<T, device::kind::opencl>& gy,
                                              const cognitive::detail::conv_plan& p, shape_t shape) {
        auto out = tensor<T, device::kind::opencl>::empty_on(w.context(), std::move(shape));
        run_conv<T>("conv_grad_x", w, gy, out, p);
        return out;
    }
    template<class T>
    tensor<T, device::kind::opencl> conv_weight(const tensor<T, device::kind::opencl>& x,
                                                const tensor<T, device::kind::opencl>& gy,
                                                const cognitive::detail::conv_plan& p, shape_t shape) {
        auto out = tensor<T, device::kind::opencl>::empty_on(x.context(), std::move(shape));
        run_conv<T>("conv_grad_w", x, gy, out, p, static_cast<cl_ulong>(p.batch));
        return out;
    }
    template<class T>
    tensor<T, device::kind::opencl> conv_value(const tensor<T, device::kind::opencl>& x,
                                               const tensor<T, device::kind::opencl>& w,
                                               const cognitive::detail::conv_plan& p, shape_t shape) {
        auto out = tensor<T, device::kind::opencl>::empty_on(x.context(), std::move(shape));
        run_conv<T>("conv_forward", x, w, out, p);
        return out;
    }

    /// `out + bias` per channel, recorded by the tensor ops themselves.
    template<class T>
    tensor<T, device::kind::opencl> add_bias(const tensor<T, device::kind::opencl>& out,
                                             const tensor<T, device::kind::opencl>& bias, std::size_t rank) {
        std::vector<std::ptrdiff_t> spec(rank + 2, 1);
        spec[1] = static_cast<std::ptrdiff_t>(bias.size());
        return out + bias.reshape(std::span<const std::ptrdiff_t>(spec));
    }

    template<std::size_t D, backend::selector B, class T>
    tensor<T, device::kind::opencl> conv_nd(const tensor<T, device::kind::opencl>& input,
                                            const tensor<T, device::kind::opencl>& weight,
                                            const tensor<T, device::kind::opencl>* bias,
                                            const conv_options<D>& opt, std::string_view where) {
        using G = tensor<T, device::kind::opencl>;
        if constexpr (!std::same_as<B, backend::automatic>) {
            backend::detail_dispatch::unsupported<B>(where, "convolution", "OpenCL tensors take backend::automatic only");
        }
        const bool batched = input.ndim() == D + 2;
        if (!batched && input.ndim() != D + 1) log::raise<log::code::conv_input_rank>(where, D + 1, D + 2, input.ndim());
        const G x = batched ? input : input.unsqueeze(0);
        const shape_t* bias_shape = bias ? &bias->shape() : nullptr;
        const auto p = cognitive::detail::make_conv_plan<D>(x.shape(), weight.shape(), bias_shape, opt, where);

        const G px = x.packed(), pw = weight.packed();
        G out = conv_value<T>(px, pw, p, p.out_shape);
        const bool need_x = x.requires_grad(), need_w = weight.requires_grad();
        if (autograd::needs_graph(x, weight)) {
            autograd::record(out, "Conv", std::array<const G*, 2>{&x, &weight},
                {need_w ? &x : nullptr, need_x ? &weight : nullptr},
                [xd = x.detach(), wd = weight.detach(), p, need_x, need_w](const G& g) {
                    autograd::grad_list<T, device::kind::opencl> r(2);
                    const G pg = g.packed();
                    if (need_x) r[0] = conv_data<T>(wd.packed(), pg, p, xd.shape());
                    if (need_w) r[1] = conv_weight<T>(xd.packed(), pg, p, wd.shape());
                    return r;
                });
        }
        if (bias) out = add_bias(out, *bias, D);
        return batched ? out : out.squeeze(0);
    }

    template<std::size_t D, backend::selector B, class T>
    tensor<T, device::kind::opencl> conv_transpose_nd(const tensor<T, device::kind::opencl>& input,
                                                      const tensor<T, device::kind::opencl>& weight,
                                                      const tensor<T, device::kind::opencl>* bias,
                                                      const conv_transpose_options<D>& opt, std::string_view where) {
        using G = tensor<T, device::kind::opencl>;
        if constexpr (!std::same_as<B, backend::automatic>) {
            backend::detail_dispatch::unsupported<B>(where, "convolution", "OpenCL tensors take backend::automatic only");
        }
        const auto fail = [&](const std::string& why) { log::raise<log::code::transposed_conv_invalid>(where, why); };
        const bool batched = input.ndim() == D + 2;
        if (!batched && input.ndim() != D + 1) fail("the input has the wrong number of dimensions");
        if (weight.ndim() != D + 2) fail("the weight needs {C_in, C_out / groups, kernel...}");
        const G x = batched ? input : input.unsqueeze(0);
        if (x.shape()[1] != weight.shape()[0]) fail("the input channels do not match the weight");

        const std::size_t channels = weight.shape()[1] * opt.groups;
        shape_t full{x.shape()[0], channels};
        conv_options<D> conv{opt.stride, opt.padding, opt.dilation, opt.groups};
        for (std::size_t d = 0; d < D; ++d) {
            const std::size_t in = x.shape()[2 + d], k = weight.shape()[2 + d];
            if (opt.stride[d] == 0 || opt.dilation[d] == 0 || k == 0 || in == 0) fail("sizes, stride and dilation must be at least 1");
            if (opt.output_padding[d] >= opt.stride[d]) fail("output_padding must be smaller than the stride");
            const std::size_t reach = (in - 1) * opt.stride[d] + opt.dilation[d] * (k - 1) + opt.output_padding[d] + 1;
            if (reach <= 2 * opt.padding[d]) fail("the padding leaves no output");
            full.push_back(reach - 2 * opt.padding[d]);
        }
        const auto p = cognitive::detail::make_conv_plan<D>(full, weight.shape(), nullptr, conv, where);
        if (bias && (bias->ndim() != 1 || bias->shape()[0] != channels)) fail("the bias needs {C_out}");

        G out = conv_data<T>(weight.packed(), x.packed(), p, full);
        const bool need_x = x.requires_grad(), need_w = weight.requires_grad();
        if (autograd::needs_graph(x, weight)) {
            autograd::record(out, "ConvTranspose", std::array<const G*, 2>{&x, &weight},
                {need_w ? &x : nullptr, need_x ? &weight : nullptr},
                [xd = x.detach(), wd = weight.detach(), p, need_x, need_w](const G& g) {
                    autograd::grad_list<T, device::kind::opencl> r(2);
                    const G pg = g.packed();
                    if (need_x) r[0] = conv_value<T>(pg, wd.packed(), p, xd.shape());
                    if (need_w) r[1] = conv_weight<T>(pg, xd.packed(), p, wd.shape());
                    return r;
                });
        }
        if (bias) out = add_bias(out, *bias, D);
        return batched ? out : out.squeeze(0);
    }
}

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> conv1d(const tensor<T, device::kind::opencl>& x,
            const tensor<T, device::kind::opencl>& w, const tensor<T, device::kind::opencl>& bias,
            const conv_options<1>& options = {}) {
        return learn::cl_ops::conv_nd<1, B>(x, w, &bias, options, "conv1d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> conv1d(const tensor<T, device::kind::opencl>& x,
            const tensor<T, device::kind::opencl>& w, const conv_options<1>& options = {}) {
        return learn::cl_ops::conv_nd<1, B>(x, w, static_cast<const tensor<T, device::kind::opencl>*>(nullptr),
                                               options, "conv1d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> conv2d(const tensor<T, device::kind::opencl>& x,
            const tensor<T, device::kind::opencl>& w, const tensor<T, device::kind::opencl>& bias,
            const conv_options<2>& options = {}) {
        return learn::cl_ops::conv_nd<2, B>(x, w, &bias, options, "conv2d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> conv2d(const tensor<T, device::kind::opencl>& x,
            const tensor<T, device::kind::opencl>& w, const conv_options<2>& options = {}) {
        return learn::cl_ops::conv_nd<2, B>(x, w, static_cast<const tensor<T, device::kind::opencl>*>(nullptr),
                                               options, "conv2d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> conv3d(const tensor<T, device::kind::opencl>& x,
            const tensor<T, device::kind::opencl>& w, const tensor<T, device::kind::opencl>& bias,
            const conv_options<3>& options = {}) {
        return learn::cl_ops::conv_nd<3, B>(x, w, &bias, options, "conv3d()");
    }
    template<backend::selector B = backend::automatic, typename T>
    tensor<T, device::kind::opencl> conv3d(const tensor<T, device::kind::opencl>& x,
            const tensor<T, device::kind::opencl>& w, const conv_options<3>& options = {}) {
        return learn::cl_ops::conv_nd<3, B>(x, w, static_cast<const tensor<T, device::kind::opencl>*>(nullptr),
                                               options, "conv3d()");
    }
}
#endif
