#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/conv_dispatch.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/conv_native.hpp>
#include <cognitive/ops/conv_plan.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/tensor/join.hpp>

/**
 * @file conv.hpp
 * @brief `conv1d`, `conv2d` and `conv3d`: convolution with stride, padding, dilation, groups and autograd.
 *
 *     auto y = cognitive::conv2d(x, w);                          // x {N, C, H, W}, w {O, C, KH, KW}
 *     auto y = cognitive::conv2d(x, w, bias);                    // bias {O}
 *     auto y = cognitive::conv2d(x, w, bias, {.stride = {2, 2}, .padding = {1, 1}});
 *     auto y = cognitive::conv2d(x, w, {.dilation = {2, 2}, .groups = 2});   // options only, no bias
 *     auto y = cognitive::conv1d<backend::onednn>(x, w, bias);   // a named backend (strict)
 *
 * Shapes and the meaning of the options are in conv_plan.hpp. An input without a batch dimension
 * ({C, ...}) gives an output without one.
 *
 * Kernel choice (see backend/conv_dispatch.hpp). `backend::automatic` (the default) uses oneDNN for float and
 * BLAS (im2col + gemm) for float and double when they are compiled in, enabled and the problem is big enough,
 * and otherwise the native kernels, which take any element type with `+` and `*`. A named backend is strict:
 * it reports an error instead of running somewhere else. Eigen and LAPACK have no convolution.
 *
 * Autograd (float and double): the gradients of the input, the weight and the bias are computed by the same
 * backend selector. They are plain tensors: the backward pass itself is not differentiable.
 */

namespace cognitive::detail {
    /// Read access to the packed (row-major, contiguous) form of up to three operands. Operands that are
    /// already packed are read where they are; the others are copied once. Empty operands read as null.
    template<typename T>
    class conv_reader {
    public:
        explicit conv_reader(std::initializer_list<const tensor<T>*> operands) {
            packed_.reserve(operands.size());
            access_.reserve(operands.size());
            std::vector<const tensor<T>*> direct;   // operands read in place: they must not share a storage
            for (const tensor<T>* t : operands) {
                bool copy = !(t->layout() == layout::row_major && properties::is_contiguous(*t));
                for (const tensor<T>* d : direct) copy = copy || t->shares_storage_with(*d);
                if (t->size() == 0) {
                    packed_.emplace_back(std::nullopt);
                    access_.emplace_back(std::nullopt);
                    ptr_.push_back(nullptr);
                    continue;
                }
                if (copy) {
                    tensor<T> c = tensor<T>::empty(t->shape(), layout::row_major);
                    join_access::write(c, *t);
                    packed_.push_back(std::move(c));
                } else {
                    direct.push_back(t);
                    packed_.push_back(t->detach());
                }
                access_.emplace_back(packed_.back()->request_read());
                ptr_.push_back(access_.back()->data() + packed_.back()->offset());
            }
        }
        const T* operator[](std::size_t i) const noexcept { return ptr_[i]; }

    private:
        std::vector<std::optional<tensor<T>>> packed_;
        std::vector<std::optional<memory::read_access<T>>> access_;
        std::vector<const T*> ptr_;
    };

    /// True when some operand is empty, which the native kernels handle without touching memory.
    inline bool conv_degenerate(const conv_plan& p) noexcept {
        return p.input_size() == 0 || p.weight_size() == 0 || p.output_size() == 0;
    }

    template<std::size_t D, backend::selector B, class T>
    tensor<T> conv_nd(const tensor<T>& input, const tensor<T>& weight, const tensor<T>* bias,
                      const conv_options<D>& opt, std::string_view where) {
        const bool batched = input.ndim() == D + 2;
        if (!batched && input.ndim() != D + 1) {
            log::raise<log::code::conv_input_rank>(where, D + 1, D + 2, input.ndim());
        }
        const tensor<T> x = batched ? input : input.unsqueeze(0);

        const shape_t* bias_shape = bias ? &bias->shape() : nullptr;
        const conv_plan plan = make_conv_plan<D>(x.shape(), weight.shape(), bias_shape, opt, where);

        tensor<T> out = tensor<T>::empty(plan.out_shape);
        if (out.size() > 0) {
            const conv_reader<T> in(bias ? std::initializer_list<const tensor<T>*>{&x, &weight, bias}
                                         : std::initializer_list<const tensor<T>*>{&x, &weight});
            auto write = out.request_write();
            const T* b = bias ? in[2] : nullptr;
            if (conv_degenerate(plan)) conv_forward_native(plan, in[0], in[1], b, write.data());
            else backend::run_conv_forward<B>(plan, in[0], in[1], b, write.data(), where);
        }

        if constexpr (autograd::differentiable<T>) {
            const bool needs = autograd::is_grad_enabled() &&
                               (x.requires_grad() || weight.requires_grad() || (bias && bias->requires_grad()));
            if (needs) {
                std::array<const tensor<T>*, 3> inputs{&x, &weight, bias};
                const std::size_t count = bias ? 3 : 2;
                const bool need_x = x.requires_grad(), need_w = weight.requires_grad(),
                           need_b = bias && bias->requires_grad();
                autograd::record(out, "Conv", std::span<const tensor<T>* const>(inputs.data(), count),
                    {need_w ? &x : nullptr, need_x ? &weight : nullptr},
                    [xd = x.detach(), wd = weight.detach(), plan, need_x, need_w, need_b, count,
                     where = std::string(where)](const tensor<T>& g) {
                        autograd::grad_list<T> r(count);
                        const conv_reader<T> in({&xd, &wd, &g});
                        const bool empty = conv_degenerate(plan);
                        if (need_x) {
                            tensor<T> gx = tensor<T>::empty(xd.shape());
                            if (gx.size() > 0) {
                                auto write = gx.request_write();
                                if (empty) conv_backward_data_native(plan, in[1], in[2], write.data());
                                else backend::run_conv_backward_data<B>(plan, in[1], in[2], write.data(), where);
                            }
                            r[0] = std::move(gx);
                        }
                        if (need_w || need_b) {
                            tensor<T> gw = tensor<T>::empty(wd.shape());
                            tensor<T> gb = tensor<T>::empty({plan.cout});
                            if (gw.size() + gb.size() > 0) {
                                auto ww = gw.request_write();
                                auto wb = gb.request_write();
                                T* bias_out = need_b ? wb.data() : nullptr;
                                if (empty) conv_backward_weight_native(plan, in[0], in[2], ww.data(), bias_out);
                                else backend::run_conv_backward_weight<B>(plan, in[0], in[2], ww.data(), bias_out, where);
                            }
                            if (need_w) r[1] = std::move(gw);
                            if (need_b) r[2] = std::move(gb);
                        }
                        return r;
                    });
            }
        }
        return batched ? out : out.squeeze(0);
    }
}

// One family per dimensionality: with / without bias, with / without options, default or named backend.
#define COGNITIVE_CONV_FAMILY(NAME, D)                                                                          \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias, const conv_options<D>& opt) { \
        return detail::conv_nd<D, B>(x, w, &bias, opt, #NAME "()");                                             \
    }                                                                                                           \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias) {                             \
        return detail::conv_nd<D, B>(x, w, &bias, conv_options<D>{}, #NAME "()");                               \
    }                                                                                                           \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const conv_options<D>& opt) {                        \
        return detail::conv_nd<D, B>(x, w, static_cast<const tensor<T>*>(nullptr), opt, #NAME "()");                                           \
    }                                                                                                           \
    template<backend::selector B, typename T>                                                                   \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w) {                                                    \
        return detail::conv_nd<D, B>(x, w, static_cast<const tensor<T>*>(nullptr), conv_options<D>{}, #NAME "()");                             \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias, const conv_options<D>& opt) { \
        return NAME<backend::automatic>(x, w, bias, opt);                                                       \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const tensor<T>& bias) {                             \
        return NAME<backend::automatic>(x, w, bias);                                                            \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w, const conv_options<D>& opt) {                        \
        return NAME<backend::automatic>(x, w, opt);                                                             \
    }                                                                                                           \
    template<typename T>                                                                                        \
        requires (properties::can_add<T> && properties::can_mul<T>)                                             \
    tensor<T> NAME(const tensor<T>& x, const tensor<T>& w) {                                                    \
        return NAME<backend::automatic>(x, w);                                                                  \
    }

namespace cognitive {
    /// One-dimensional convolution: x {N, C, L} or {C, L}, w {O, C / groups, K}, bias {O}.
    COGNITIVE_CONV_FAMILY(conv1d, 1)
    /// Two-dimensional convolution: x {N, C, H, W} or {C, H, W}, w {O, C / groups, KH, KW}, bias {O}.
    COGNITIVE_CONV_FAMILY(conv2d, 2)
    /// Three-dimensional convolution: x {N, C, D, H, W} or {C, D, H, W}, w {O, C / groups, KD, KH, KW}, bias {O}.
    COGNITIVE_CONV_FAMILY(conv3d, 3)
}

#undef COGNITIVE_CONV_FAMILY
