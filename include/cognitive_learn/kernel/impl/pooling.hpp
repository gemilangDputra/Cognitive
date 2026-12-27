#pragma once

#include <cognitive_learn/module.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive_learn/kernel/onednn/pool_onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive_learn/functional/pool_plan.hpp>
#include <cognitive_learn/kernel/native/pool_native.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/numeric_traits.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file pooling.hpp
 * @brief Implementation behind cognitive_learn/functional/pooling.hpp: validation, kernel calls, autograd.
 */

namespace cognitive {
    namespace detail {
        /// Validates a batched call (`x` is {N, C, spatial...}); `out_shape` receives the shape of the result.
        template<std::size_t D>
        pool_plan make_pool_plan(const shape_t& x, const pool_options<D>& opt, bool is_max, std::string_view where,
                                 shape_t& out_shape) {
            pool_plan p;
            p.rank = D;
            p.batch = x[0];
            p.channels = x[1];
            p.is_max = is_max;
            p.count_include_pad = opt.count_include_pad;
            out_shape = {p.batch, p.channels};
            for (std::size_t d = 0; d < D; ++d) {
                const std::size_t i = d + 3 - D;
                const std::size_t k = opt.kernel[d];
                const std::size_t s = opt.stride[d] == 0 ? k : opt.stride[d];
                const std::size_t pad = opt.padding[d];
                const std::size_t dil = opt.dilation[d];
                const std::size_t in = x[2 + d];
                const auto fail = [&] { log::raise<log::code::pool_options_invalid>(where, k, s, pad, dil, in); };
                if (k == 0 || pad > k / 2 || dil == 0 || (!is_max && dil != 1) || in == 0) fail();
                const std::size_t span = dil * (k - 1) + 1;      // length a dilated window covers
                if (in + 2 * pad < span) fail();
                std::size_t o = (in + 2 * pad - span + (opt.ceil_mode ? s - 1 : 0)) / s + 1;
                if (opt.ceil_mode && (o - 1) * s >= in + pad) --o;
                // A dilated window can fall entirely on padding: there is nothing to pool there.
                if (dil > 1) {
                    for (std::size_t n = 0; n < o; ++n) {
                        const std::size_t start = n * s;
                        const std::size_t j = start >= pad ? 0 : (pad - start + dil - 1) / dil;
                        if (j >= k || start + j * dil >= pad + in) fail();
                    }
                }
                const std::size_t reach = (o - 1) * s + span;
                p.in[i] = in;
                p.kernel[i] = k;
                p.stride[i] = s;
                p.pad[i] = pad;
                p.dil[i] = dil;
                p.pad_right[i] = reach > in + 2 * pad ? reach - in - pad : pad;
                p.out[i] = o;
                out_shape.push_back(p.out[i]);
            }

            return p;
        }

        template<std::size_t D, backend::selector B, class T>
        tensor<T> pool_nd(const tensor<T>& input, const pool_options<D>& opt, bool is_max, std::string_view where) {
            const bool batched = input.ndim() == D + 2;
            if (!batched && input.ndim() != D + 1) {
                log::raise<log::code::pool_input_rank>(where, D + 1, D + 2, input.ndim());
            }
            const tensor<T> x = batched ? input : input.unsqueeze(0);

            shape_t out_shape;
            const pool_plan p = make_pool_plan<D>(x.shape(), opt, is_max, where, out_shape);

            const bool needs = autograd::differentiable<T> && autograd::needs_graph(x);
            const tensor<T> px = detail::packed(x);
            tensor<T> out = tensor<T>::empty(out_shape);
            bool used_onednn = false;
            std::shared_ptr<void> state;

            if constexpr (std::same_as<B, backend::onednn>) {
                if constexpr (!config::has_onednn) backend::detail_dispatch::not_compiled<B>(where);
                else if constexpr (!backend::onednn_scalar<T>) {
                    backend::detail_dispatch::unsupported<B>(where, "pooling", "the element type is not float");
                }
            } else if constexpr (!std::same_as<B, backend::native> && !std::same_as<B, backend::automatic>) {
                backend::detail_dispatch::unsupported<B>(where, "pooling", "this backend has no pooling kernel");
            }

            if (out.size() > 0) {
                const auto in = px.request_read();
                auto write = out.request_write();
                const T* src = in.data() + px.offset();
#if COGNITIVE_HAS_ONEDNN
                if constexpr (backend::onednn_scalar<T> && !std::same_as<B, backend::native>) {
                    const bool wanted = std::same_as<B, backend::onednn> ||
                        (backend::onednn_enabled() && x.size() >= backend::onednn_min_elements);
                    if (wanted) used_onednn = backend::pool_forward_onednn(p, src, write.data(), needs, state);
                    if (std::same_as<B, backend::onednn> && !used_onednn) {
                        backend::detail_dispatch::unsupported<B>(where, "pooling", "oneDNN has no kernel for these sizes");
                    }
                }
#endif
                if (!used_onednn) pool_forward_native(p, src, write.data());
                backend::note(used_onednn ? backend::kind::onednn : backend::kind::native);
            }

            if constexpr (autograd::differentiable<T>) {
                if (needs) {
                    autograd::record(out, "Pool", std::array<const tensor<T>*, 1>{&x}, {&x},
                        [xd = px.detach(), p, used_onednn, state, where = std::string(where)](const tensor<T>& g) {
                            tensor<T> gx = tensor<T>::zeros(xd.shape());
                            const tensor<T> pg = detail::packed(g);
                            if (gx.size() > 0 && pg.size() > 0) {
                                const auto in = xd.request_read();
                                const auto grad = pg.request_read();
                                auto write = gx.request_write();
                                bool done = false;
#if COGNITIVE_HAS_ONEDNN
                                if constexpr (backend::onednn_scalar<T>) {
                                    if (used_onednn) {
                                        done = backend::pool_backward_onednn(p, grad.data() + pg.offset(), write.data(), state);
                                        if (!done) log::info<log::code::onednn_fallback>(where, "the pooling gradient", "native kernel");
                                    }
                                }
#endif
                                if (!done) pool_backward_native(p, in.data() + xd.offset(), grad.data() + pg.offset(), write.data());
                            }
                            autograd::grad_list<T> r;
                            r.emplace_back(std::move(gx));
                            return r;
                        });
                }
            }
            return batched ? out : out.squeeze(0);
        }
    }
}
