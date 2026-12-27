#pragma once

/**
 * @file nn/layers/embedding.hpp
 * @brief Lookup table of trainable vectors: every id becomes one row of the weight.
 *
 *     nn::embedding<float> emb(100, 16);          // 100 ids, 16 numbers each; weight {100, 16}
 *     auto y = emb(ids);                          // ids {N, L} (whole numbers) -> y {N, L, 16}
 *
 *     nn::embedding<float> e2(100, 16, 0);        // id 0 is padding: a zero row that is never trained
 *
 * The ids are a tensor of the layer's element type holding whole numbers, which is what
 * `tokenizer.encode<float>(...)` produces. `lookup(ids)` takes ids of any other number type
 * (`tensor<std::int64_t>`). The output is the shape of the ids plus a last dimension of `dim`, so the layer
 * does not depend on the batch layout. An id outside `[0, num_embeddings)` reports an error.
 * The weight starts as N(0, 1), like PyTorch; the padding row (if any) as zeros.
 * `functional::embedding` is the same without a layer object.
 */

#include <cognitive_learn/functional/embedding.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <optional>
#include <vector>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class embedding : public module<embedding<T, V>, T, V> {
        public:
        /// @param num_embeddings number of ids (rows of the weight)
        /// @param dim            size of each vector
        /// @param padding_idx    optional id whose row is zero and receives no gradient
        embedding(std::size_t num_embeddings, std::size_t dim, std::optional<std::size_t> padding_idx = std::nullopt)
            : rows_(num_embeddings), dim_(dim), padding_idx_(padding_idx) {
            if (padding_idx_ && *padding_idx_ >= rows_) {
                log::raise<log::code::embedding_index>("embedding()", static_cast<unsigned long long>(*padding_idx_), rows_);
            }
            tensor<T> initial = tensor<T>::randn({num_embeddings, dim});
            if (padding_idx_ && dim_ != 0) {
                auto write = initial.request_write();
                for (std::size_t k = 0; k < dim_; ++k) write.data()[*padding_idx_ * dim_ + k] = T{};
            }
            weight_ = this->parameter(initial);
        }

        /// `x` holds ids as whole numbers of type `T`; the result has `x`'s shape plus `{dim}`.
        tensor<T, V> forward(const tensor<T, V>& x) { return functional::embedding(x, weight_, padding_idx_); }

        /// The same for ids of another number type.
        template<class I>
        tensor<T, V> lookup(const tensor<I, V>& ids) { return functional::embedding(ids, weight_, padding_idx_); }

        /// Appends the weight.
        void collect_parameters(std::vector<tensor<T, V>*>& out) { out.push_back(&weight_); }

        std::size_t num_embeddings() const noexcept { return rows_; }
        std::size_t embedding_dim() const noexcept { return dim_; }
        std::optional<std::size_t> padding_idx() const noexcept { return padding_idx_; }
        const tensor<T, V>& weight() const noexcept { return weight_; }

        private:
        std::size_t rows_;
        std::size_t dim_;
        std::optional<std::size_t> padding_idx_;
        tensor<T, V> weight_ = tensor<T, V>::zeros({0});
    };
}
