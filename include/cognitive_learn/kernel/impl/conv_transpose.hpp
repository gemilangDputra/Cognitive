#pragma once

#include <cognitive_learn/module.hpp>
#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <cognitive_learn/functional/convolution.hpp>
#include <cognitive_learn/functional/conv_transpose_plan.hpp>

/**
 * @file conv_transpose.hpp
 * @brief Implementation behind cognitive_learn/functional/conv_transpose.hpp: validation, kernel calls, autograd.
 */

namespace cognitive {
    namespace detail {
        template<std::size_t D, backend::selector B, class T>
        tensor<T> conv_transpose_nd(const tensor<T>& input, const tensor<T>& weight, const tensor<T>* bias,
                                    const conv_transpose_options<D>& opt, std::string_view where) {
            const auto fail = [&](const std::string& why) { log::raise<log::code::transposed_conv_invalid>(where, why); };
            const bool batched = input.ndim() == D + 2;
            if (!batched && input.ndim() != D + 1) fail("the input has the wrong number of dimensions");
            if (weight.ndim() != D + 2) fail("the weight needs {C_in, C_out / groups, kernel...}");
            const tensor<T> x = batched ? input : input.unsqueeze(0);
            if (x.shape()[1] != weight.shape()[0]) fail("the input channels do not match the weight");

            const std::size_t out_channels = weight.shape()[1] * opt.groups;
            shape_t full{x.shape()[0], out_channels};
            conv_options<D> conv;
            conv.stride = opt.stride;
            conv.padding = opt.padding;
            conv.dilation = opt.dilation;
            conv.groups = opt.groups;
            for (std::size_t d = 0; d < D; ++d) {
                const std::size_t in = x.shape()[2 + d], k = weight.shape()[2 + d];
                if (opt.stride[d] == 0 || opt.dilation[d] == 0 || k == 0 || in == 0) fail("sizes, stride and dilation must be at least 1");
                if (opt.output_padding[d] >= opt.stride[d]) fail("output_padding must be smaller than the stride");
                const std::size_t reach = (in - 1) * opt.stride[d] + opt.dilation[d] * (k - 1) + opt.output_padding[d] + 1;
                if (reach <= 2 * opt.padding[d]) fail("the padding leaves no output");
                full.push_back(reach - 2 * opt.padding[d]);
            }
            // The plan of the convolution this is the adjoint of: {N, C_out, full} -> {N, C_in, spatial}.
            const conv_plan plan = make_conv_plan<D>(full, weight.shape(), nullptr, conv, where);
            if (bias && (bias->ndim() != 1 || bias->shape()[0] != out_channels)) fail("the bias needs {C_out}");

            tensor<T> out = tensor<T>::empty(full);
            const std::size_t per_channel = plan.in_volume();
            if (out.size() > 0) {
                const conv_reader<T> in({&x, &weight});
                auto write = out.request_write();
                if (conv_degenerate(plan)) conv_backward_data_native(plan, in[1], in[0], write.data());
                else backend::run_conv_backward_data<B>(plan, in[1], in[0], write.data(), where);
                if (bias) {
                    const conv_reader<T> b({bias});
                    for (std::size_t i = 0; i < out.size(); ++i) write.data()[i] += b[0][(i / per_channel) % out_channels];
                }
            }

            if constexpr (autograd::differentiable<T>) {
                const bool need_x = x.requires_grad(), need_w = weight.requires_grad(),
                           need_b = bias && bias->requires_grad();
                if (autograd::is_grad_enabled() && (need_x || need_w || need_b)) {
                    std::array<const tensor<T>*, 3> inputs{&x, &weight, bias};
                    const std::size_t count = bias ? 3 : 2;
                    autograd::record(out, "ConvTranspose", std::span<const tensor<T>* const>(inputs.data(), count),
                        {need_w ? &x : nullptr, need_x ? &weight : nullptr},
                        [xd = x.detach(), wd = weight.detach(), plan, need_x, need_w, need_b, count, per_channel,
                         out_channels, where = std::string(where)](const tensor<T>& g) {
                            autograd::grad_list<T> r(count);
                            const conv_reader<T> in({&xd, &wd, &g});
                            const bool empty = conv_degenerate(plan);
                            if (need_x) {
                                tensor<T> gx = tensor<T>::empty(xd.shape());
                                if (gx.size() > 0) {
                                    auto write = gx.request_write();
                                    if (empty) conv_forward_native(plan, in[2], in[1], static_cast<const T*>(nullptr), write.data());
                                    else backend::run_conv_forward<B>(plan, in[2], in[1], static_cast<const T*>(nullptr), write.data(), where);
                                }
                                r[0] = std::move(gx);
                            }
                            if (need_w) {
                                tensor<T> gw = tensor<T>::empty(wd.shape());
                                if (gw.size() > 0) {
                                    auto write = gw.request_write();
                                    T* no_bias = nullptr;
                                    if (empty) conv_backward_weight_native(plan, in[2], in[0], write.data(), no_bias);
                                    else backend::run_conv_backward_weight<B>(plan, in[2], in[0], write.data(), no_bias, where);
                                }
                                r[1] = std::move(gw);
                            }
                            if (need_b) {
                                tensor<T> gb = tensor<T>::zeros({out_channels});
                                auto write = gb.request_write();
                                const std::size_t total = plan.batch * out_channels * per_channel;
                                for (std::size_t i = 0; i < total; ++i) write.data()[(i / per_channel) % out_channels] += in[2][i];
                                r[2] = std::move(gb);
                            }
                            return r;
                        });
                }
            }
            return batched ? out : out.squeeze(0);
        }
    }
}
