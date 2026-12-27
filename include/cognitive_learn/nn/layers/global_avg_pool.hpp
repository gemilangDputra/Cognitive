#pragma once

/**
 * @file nn/layers/global_avg_pool.hpp
 * @brief `nn::global_avg_pool`: {N, C, spatial...} -> {N, C} (or keeps the spatial dimensions as 1).
 */

#include <cognitive_learn/functional/pool.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class global_avg_pool : public stateless_module<global_avg_pool<T, V>, T, V> {
        public:
        explicit global_avg_pool(bool keepdim = false) : keepdim_(keepdim) {}

        tensor<T, V> forward(const tensor<T, V>& x) { return functional::global_avg_pool(x, keepdim_); }

        private:
        bool keepdim_;
    };
}
