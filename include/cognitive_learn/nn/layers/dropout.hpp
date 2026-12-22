#pragma once

/**
 * @file nn/layers/dropout.hpp
 * @brief Dropout as a layer: in training mode, zeroes elements with probability `p` and scales the rest by `1 / (1 - p)`.
 *
 *     nn::dropout<float> drop(0.3);
 *     auto y = drop(x);               // training mode (the default): random zeros
 *     drop.eval();
 *     auto z = drop(x);               // evaluation mode: x unchanged
 *
 * Inside `nn::sequential`, `model.eval()` / `model.train()` switch every dropout in it, and the `trainer`
 * does it for `fit`, `predict` and `evaluate`. It does not depend on the batch layout. Stateless: it has
 * no parameters. `functional::dropout` is the same without a layer object.
 */

#include <cognitive_learn/functional/dropout.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class dropout : public module<dropout<T>, T> {
        public:
        /// @param p probability of zeroing an element, in [0, 1]
        explicit dropout(double p = 0.5) : p_(p) {
            if (!(p >= 0.0 && p <= 1.0)) log::raise<log::code::dropout_probability>("dropout()", p);
        }

        tensor<T> forward(const tensor<T>& x) { return functional::dropout(x, p_, this->training()); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        double p() const noexcept { return p_; }

        private:
        double p_;
    };
}
