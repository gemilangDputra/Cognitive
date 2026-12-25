#pragma once

#include <cognitive_learn/module.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>

/**
 * @file conv_plan.hpp
 * @brief Options and shape rules of `conv1d`, `conv2d` and `conv3d`.
 *
 *     input    {N, C_in, *spatial}   or  {C_in, *spatial}         (no batch: the output has none either)
 *     weight   {C_out, C_in / groups, *kernel}
 *     bias     {C_out}                                            (optional)
 *     output   {N, C_out, *out}      with  out = (in + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1
 *
 * Like deep-learning libraries, "convolution" here is cross-correlation: the kernel is not flipped.
 * Padding is zeros, equal on both sides. `groups` splits the channels into independent groups
 * (`groups == C_in == C_out` is a depthwise convolution).
 *
 * All kernels work on a `conv_plan`, which describes any of the three with three spatial slots
 * (depth, height, width): a 1-d convolution uses the last slot and a 2-d one the last two, and the unused
 * slots have extent 1, so one set of loops serves all of them.
 */

namespace cognitive {
    /// Stride, padding, dilation and groups of a `D`-dimensional convolution (one value per spatial dimension).
    template<std::size_t D>
    struct conv_options {
        std::array<std::size_t, D> stride = filled(1);
        std::array<std::size_t, D> padding = filled(0);
        std::array<std::size_t, D> dilation = filled(1);
        std::size_t groups = 1;

        static constexpr std::array<std::size_t, D> filled(std::size_t v) {
            std::array<std::size_t, D> a{};
            for (auto& x : a) x = v;
            return a;
        }
    };

    using conv1d_options = conv_options<1>;
    using conv2d_options = conv_options<2>;
    using conv3d_options = conv_options<3>;
}

namespace cognitive::detail {
    /// Everything a convolution kernel needs, with the spatial dimensions padded to three slots.
    struct conv_plan {
        std::size_t rank = 0;                  ///< spatial dimensions of the user's call (1, 2 or 3)
        std::size_t batch = 0, cin = 0, cout = 0, groups = 1, cin_g = 0, cout_g = 0;
        std::array<std::size_t, 3> in{1, 1, 1}, kernel{1, 1, 1}, out{1, 1, 1};
        std::array<std::size_t, 3> stride{1, 1, 1}, pad{0, 0, 0}, dil{1, 1, 1};
        bool has_bias = false;
        shape_t out_shape;                     ///< {batch, cout, *out} as the user sees it

        std::size_t in_volume() const noexcept { return in[0] * in[1] * in[2]; }
        std::size_t out_volume() const noexcept { return out[0] * out[1] * out[2]; }
        std::size_t kernel_volume() const noexcept { return kernel[0] * kernel[1] * kernel[2]; }
        /// Multiply-adds of one forward pass.
        std::size_t work() const noexcept { return batch * cout * cin_g * kernel_volume() * out_volume(); }
        std::size_t input_size() const noexcept { return batch * cin * in_volume(); }
        std::size_t weight_size() const noexcept { return cout * cin_g * kernel_volume(); }
        std::size_t output_size() const noexcept { return batch * cout * out_volume(); }
    };

    /// Validates a batched call (`x` is {N, C_in, ...}) and builds its plan. `bias_shape` is null without a bias.
    template<std::size_t D>
    conv_plan make_conv_plan(const shape_t& x, const shape_t& w, const shape_t* bias_shape,
                             const conv_options<D>& opt, std::string_view where) {
        static_assert(D >= 1 && D <= 3, "convolutions have 1, 2 or 3 spatial dimensions");
        using log::code;

        conv_plan p;
        p.rank = D;
        if (x.size() != D + 2) log::raise<code::conv_input_rank>(where, D + 1, D + 2, x.size());
        if (w.size() != D + 2) log::raise<code::conv_weight_shape>(where, D + 2, shape_text(w));
        for (std::size_t i = 0; i < D; ++i) {
            if (w[2 + i] == 0) log::raise<code::conv_weight_shape>(where, D + 2, shape_text(w));
        }

        p.batch = x[0];
        p.cin = x[1];
        p.cout = w[0];
        p.groups = opt.groups;
        if (p.groups == 0 || p.cin % p.groups != 0 || p.cout % p.groups != 0) {
            log::raise<code::conv_groups>(where, opt.groups, p.cin, p.cout);
        }
        p.cin_g = p.cin / p.groups;
        p.cout_g = p.cout / p.groups;
        if (w[1] != p.cin_g) log::raise<code::conv_channel_mismatch>(where, p.cin, w[1] * p.groups, w[1], p.groups);

        for (std::size_t i = 0; i < D; ++i) {
            if (opt.stride[i] == 0) log::raise<code::conv_param>(where, "stride", "0");
            if (opt.dilation[i] == 0) log::raise<code::conv_param>(where, "dilation", "0");
        }

        for (std::size_t i = 0; i < D; ++i) {
            const std::size_t slot = 3 - D + i;
            const std::size_t extent = x[2 + i], k = w[2 + i];
            const std::size_t padded = extent + 2 * opt.padding[i];
            const std::size_t dilated = opt.dilation[i] * (k - 1) + 1;
            if (padded < dilated) log::raise<code::conv_too_small>(where, padded, dilated, i);
            p.in[slot] = extent;
            p.kernel[slot] = k;
            p.stride[slot] = opt.stride[i];
            p.pad[slot] = opt.padding[i];
            p.dil[slot] = opt.dilation[i];
            p.out[slot] = (padded - dilated) / opt.stride[i] + 1;
        }

        if (bias_shape) {
            if (bias_shape->size() != 1 || (*bias_shape)[0] != p.cout) {
                log::raise<code::conv_bias_shape>(where, p.cout, shape_text(*bias_shape));
            }
            p.has_bias = true;
        }

        p.out_shape = {p.batch, p.cout};
        for (std::size_t i = 0; i < D; ++i) p.out_shape.push_back(p.out[3 - D + i]);
        return p;
    }
}
