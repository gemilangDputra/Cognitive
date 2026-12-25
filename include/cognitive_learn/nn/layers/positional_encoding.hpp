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
    template<class T>
    class positional_encoding : public module<positional_encoding<T>, T> {
        public:
        explicit positional_encoding(std::size_t offset = 0) : offset_(offset) {}

        tensor<T> forward(const tensor<T>& x) { return functional::positional_encoding(x, offset_); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        private:
        std::size_t offset_;
    };

    /// Rotary position embedding; the last dimension must be even.
    template<class T>
    class rotary_embedding : public module<rotary_embedding<T>, T> {
        public:
        explicit rotary_embedding(std::size_t offset = 0, double base = 10000.0) : offset_(offset), base_(base) {}

        tensor<T> forward(const tensor<T>& x) { return functional::rotary_embedding(x, offset_, base_); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        private:
        std::size_t offset_;
        double base_;
    };
}
