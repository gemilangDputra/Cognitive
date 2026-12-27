#pragma once

/**
 * @file nn/layers/positional_encoding.hpp
 * @brief `nn::positional_encoding` and `nn::rotary_embedding` for {..., length, dim}. No parameters.
 */

#include <cognitive_learn/functional/positional.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    /// Adds the sinusoidal position table.
    template<class T, device::kind V = device::kind::cpu>
    class positional_encoding : public stateless_module<positional_encoding<T, V>, T, V> {
        public:
        explicit positional_encoding(std::size_t offset = 0) : offset_(offset) {}

        tensor<T, V> forward(const tensor<T, V>& x) { return functional::positional_encoding(x, offset_); }

        private:
        std::size_t offset_;
    };

    /// Rotary position embedding; the last dimension must be even.
    template<class T, device::kind V = device::kind::cpu>
    class rotary_embedding : public stateless_module<rotary_embedding<T, V>, T, V> {
        public:
        explicit rotary_embedding(std::size_t offset = 0, double base = 10000.0) : offset_(offset), base_(base) {}

        tensor<T, V> forward(const tensor<T, V>& x) { return functional::rotary_embedding(x, offset_, base_); }

        private:
        std::size_t offset_;
        double base_;
    };
}
