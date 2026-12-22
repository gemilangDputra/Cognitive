#pragma once

/**
 * @file nn/layers/flatten.hpp
 * @brief Merges dimensions `start_dim .. end_dim` into one, so a convolution can feed `nn::linear`.
 *
 *     nn::flatten<float> f;           // start_dim 1, end_dim -1: keep the batch dimension
 *     auto y = f(x);                  // x {N, C, H, W} -> y {N, C * H * W}
 *
 *     nn::flatten<float> g(0);        // everything into one dimension
 *     nn::flatten<float> h(2, 3);     // {N, C, H, W} -> {N, C, H * W}
 *
 * The default is for `batch_layout::batch_first`: dimension 0 is the batch and stays. A tensor with nothing to
 * merge (for the default, one that is already 2-d or lower) is returned as it is. A negative dimension counts
 * from the end. Stateless: it has no parameters. `functional::flatten` is the same without a layer object.
 */

#include <cognitive_learn/functional/flatten.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class flatten : public module<flatten<T>, T> {
        public:
        /// @param start_dim first dimension to merge (default 1)
        /// @param end_dim   last dimension to merge (default -1, the last one)
        explicit flatten(std::ptrdiff_t start_dim = 1, std::ptrdiff_t end_dim = -1) noexcept
            : start_(start_dim), end_(end_dim) {}

        tensor<T> forward(const tensor<T>& x) {
            // A non-negative start at or past the last dimension leaves nothing to merge.
            if (start_ >= 0 && static_cast<std::size_t>(start_) + 1 >= x.ndim() && end_ == -1) return x;
            return functional::flatten(x, start_, end_);
        }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        std::ptrdiff_t start_dim() const noexcept { return start_; }
        std::ptrdiff_t end_dim() const noexcept { return end_; }

        private:
        std::ptrdiff_t start_;
        std::ptrdiff_t end_;
    };
}
