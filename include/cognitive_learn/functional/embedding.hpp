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

#include <cognitive_learn/kernel/native/embedding_native.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_number_like.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/kernel/impl/embedding.hpp>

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
