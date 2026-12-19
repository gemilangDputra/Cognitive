#pragma once

/**
 * @file nn/layers/flatten.hpp
 * @brief Merges every dimension after the batch into one, so a convolution can feed `nn::linear`.
 *
 *     nn::flatten<float> f;
 *     auto y = f(x);        // x {N, C, H, W} -> y {N, C * H * W}
 *
 * It is for `batch_layout::batch_first`: dimension 0 is the batch and stays. A tensor that is already
 * 2-d, or lower, is returned as it is. Stateless: it has no parameters.
 */

#include <cognitive_learn/nn/module.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class flatten : public module<flatten<T>, T> {
        public:
        tensor<T> forward(const tensor<T>& x) { return x.ndim() <= 2 ? x : x.flatten(1, -1); }
        void collect_parameters(std::vector<tensor<T>*>&) {}
    };
}
