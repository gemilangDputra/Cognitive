#pragma once

/**
 * @file functional/embedding.hpp
 * @brief Table lookup: `embedding(ids, weight)` replaces every id by one row of `weight`.
 *
 *     auto w = tensor<float>::randn({100, 16});      // 100 tokens, 16 numbers each
 *     auto y = functional::embedding(ids, w);        // ids {N, L} -> y {N, L, 16}
 *     auto z = functional::embedding(ids, w, 0);     // row 0 is the padding row: no gradient
 *
 * `ids` is a tensor of any number type holding whole numbers (the tokenizer gives `tensor<float>`,
 * `tensor<std::int64_t>` works too). The result has the shape of `ids` plus a last dimension of `dim`.
 * An id outside `[0, rows)`, or a value that is NaN, Inf or not whole, reports an error.
 *
 * Gradient: only `weight` is differentiable. Each output row sends its gradient back to the row it was
 * read from, and rows read several times add up. The row of `padding_idx` receives none.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <cognitive_learn/device_checks.hpp>
#include <cognitive_learn/text/token_id.hpp>
#include <cognitive_learn/kernel/native/embedding_native.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_number_like.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/kernel/impl/embedding.hpp>
#include <cognitive_learn/kernel/opencl/rows.hpp>

namespace cognitive::learn::functional {

    /// Rows of `weight` ({rows, dim}) picked by `ids`. See the file comment.
    template<class I, class T>
        requires (detail::embedding_id<I> && properties::can_float_math<T>)
    tensor<T> embedding(const tensor<I>& ids, const tensor<T>& weight, std::optional<std::size_t> padding_idx = std::nullopt) {
        if (weight.ndim() != 2) log::raise<log::code::embedding_weight>("embedding()", shape_text(weight.shape()));
        const std::size_t rows = weight.shape()[0];
        const std::size_t dim = weight.shape()[1];
        if (padding_idx && *padding_idx >= rows) {
            log::raise<log::code::embedding_index>("embedding()", static_cast<unsigned long long>(*padding_idx), rows);
        }

        // Every id, in row-major order, checked once; the backward pass reuses the list.
        std::vector<std::size_t> picked;
        picked.reserve(ids.size());
        if (ids.size() != 0) {
            const tensor<I> packed_ids = cognitive::detail::packed(ids);
            const auto in = packed_ids.request_read();
            const I* p = in.data() + packed_ids.offset();
            for (std::size_t i = 0; i < ids.size(); ++i) picked.push_back(detail::embedding_row(p[i], rows));
        }

        shape_t out_shape = ids.shape();
        out_shape.push_back(dim);
        tensor<T> out = tensor<T>::empty(out_shape);
        if (out.size() != 0) {
            const tensor<T> packed_w = cognitive::detail::packed(weight);
            const auto win = packed_w.request_read();
            auto write = out.request_write();
            const T* w = win.data() + packed_w.offset();
            T* y = write.data();
            detail::embedding_gather(picked, dim, w, y);
        }

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(weight)) {
                autograd::record(out, "Embedding", std::array{&weight},
                                 [picked = std::move(picked), rows, dim, padding_idx](const tensor<T>& g) {
                    tensor<T> gw = tensor<T>::zeros({rows, dim});
                    if (gw.size() != 0 && !picked.empty()) {
                        const tensor<T> pg = cognitive::detail::packed(g);
                        const auto gin = pg.request_read();
                        auto write = gw.request_write();
                        const T* src = gin.data() + pg.offset();
                        T* dst = write.data();
                        detail::embedding_scatter(picked, dim, padding_idx, src, dst);
                    }
                    autograd::grad_list<T> r;
                    r.emplace_back(std::move(gw));
                    return r;
                });
            }
        }
        return out;
    }
}

#if COGNITIVE_HAS_OPENCL
namespace cognitive::learn::functional {
    /**
     * @brief OpenCL form: `ids` and `weight` are both on the device.
     * With device checks off, a bad id gives a row of NaN and takes no gradient.
     */
    template<class I, class T>
        requires (detail::embedding_id<I> && properties::can_float_math<T>)
    tensor<T, device::kind::opencl> embedding(const tensor<I, device::kind::opencl>& ids,
                                             const tensor<T, device::kind::opencl>& weight,
                                             std::optional<std::size_t> padding_idx = std::nullopt) {
        using G = tensor<T, device::kind::opencl>;
        // Dependent on `T`, so this header does not need the OpenCL tensor until it is used.
        using Ids = tensor<std::conditional_t<std::is_void_v<T>, T, std::int64_t>, device::kind::opencl>;
        if (weight.ndim() != 2) log::raise<log::code::embedding_weight>("embedding()", shape_text(weight.shape()));
        const std::size_t rows = weight.shape()[0];
        const std::size_t dim = weight.shape()[1];
        if (padding_idx && *padding_idx >= rows) {
            log::raise<log::code::embedding_index>("embedding()", static_cast<unsigned long long>(*padding_idx), rows);
        }
        shape_t out_shape = ids.shape();
        out_shape.push_back(dim);
        if (ids.size() == 0 || dim == 0) return G::zeros(out_shape);

        const auto given = ids.detach().copy();
        Ids picked = given.template astype<std::int64_t>().reshape({static_cast<std::ptrdiff_t>(ids.size())});
        if constexpr (std::is_floating_point_v<I>) {
            // A fraction or NaN becomes row -1, which does not exist.
            const Ids whole = (picked.reshape(std::span<const std::ptrdiff_t>(
                std::vector<std::ptrdiff_t>(ids.shape().begin(), ids.shape().end()))).template astype<I>() == given)
                .template astype<std::int64_t>().reshape({static_cast<std::ptrdiff_t>(ids.size())});
            picked = picked * whole + (whole - std::int64_t{1});
        }
        if constexpr (cognitive::learn::config::device_checks) {
            if (!((picked >= std::int64_t{0}) && (picked < static_cast<std::int64_t>(rows))).all()) {
                const auto host = cognitive::learn::text::read_flat(given.to_host());
                for (const I& v : host) (void)detail::embedding_row(v, rows);   // names the bad id
            }
        }
        G out = cognitive::learn::cl_ops::take_rows(weight.detach(), picked).reshape(std::span<const std::ptrdiff_t>(
            std::vector<std::ptrdiff_t>(out_shape.begin(), out_shape.end())));

        if (autograd::needs_graph(weight)) {
            const std::int64_t skip = padding_idx ? static_cast<std::int64_t>(*padding_idx) : -1;
            autograd::record(out, "Embedding", std::array{&weight}, [picked, rows, dim, skip](const G& g) {
                autograd::grad_list<T, device::kind::opencl> r;
                r.emplace_back(cognitive::learn::cl_ops::add_rows(picked, g.copy().reshape({static_cast<std::ptrdiff_t>(picked.size()),
                                                                     static_cast<std::ptrdiff_t>(dim)}), rows, skip));
                return r;
            });
        }
        return out;
    }
}
#endif
