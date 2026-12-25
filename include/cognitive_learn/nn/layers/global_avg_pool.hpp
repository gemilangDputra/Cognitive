#pragma once

/**
 * @file nn/layers/global_avg_pool.hpp
 * @brief `nn::global_avg_pool`: {N, C, spatial...} -> {N, C} (or keeps the spatial dimensions as 1).
 */

#include <cognitive_learn/functional/pool.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class global_avg_pool : public module<global_avg_pool<T>, T> {
        public:
        explicit global_avg_pool(bool keepdim = false) : keepdim_(keepdim) {}

        tensor<T> forward(const tensor<T>& x) { return functional::global_avg_pool(x, keepdim_); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        private:
        bool keepdim_;
    };
}
