#pragma once

/**
 * @file nn/layers/avg_pool.hpp
 * @brief `nn::avg_pool1d`, `avg_pool2d`, `avg_pool3d`: the layer form of `functional::avg_pool*`. No parameters.
 *
 *     nn::avg_pool2d<float> pool(2);          // kernel 2, stride 2
 *     nn::avg_pool2d<float> p(3, 1, 1);       // kernel, stride, padding
 */

#include <cognitive_learn/functional/pool.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    template<class T, backend::selector B = backend::automatic>
    class avg_pool1d : public module<avg_pool1d<T, B>, T> {
        public:
        explicit avg_pool1d(const cognitive::pool_options<1>& options) : options_(options) {}
        explicit avg_pool1d(std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0,
                            bool ceil_mode = false, bool count_include_pad = true)
            : options_(functional::detail::uniform_pool_options<1>(kernel, stride, padding, 1, ceil_mode,
                                                                  count_include_pad)) {}

        tensor<T> forward(const tensor<T>& x) { return functional::avg_pool1d<B>(x, options_); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        private:
        cognitive::pool_options<1> options_;
    };
    template<class T, backend::selector B = backend::automatic>
    class avg_pool2d : public module<avg_pool2d<T, B>, T> {
        public:
        explicit avg_pool2d(const cognitive::pool_options<2>& options) : options_(options) {}
        explicit avg_pool2d(std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0,
                            bool ceil_mode = false, bool count_include_pad = true)
            : options_(functional::detail::uniform_pool_options<2>(kernel, stride, padding, 1, ceil_mode,
                                                                  count_include_pad)) {}

        tensor<T> forward(const tensor<T>& x) { return functional::avg_pool2d<B>(x, options_); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        private:
        cognitive::pool_options<2> options_;
    };
    template<class T, backend::selector B = backend::automatic>
    class avg_pool3d : public module<avg_pool3d<T, B>, T> {
        public:
        explicit avg_pool3d(const cognitive::pool_options<3>& options) : options_(options) {}
        explicit avg_pool3d(std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0,
                            bool ceil_mode = false, bool count_include_pad = true)
            : options_(functional::detail::uniform_pool_options<3>(kernel, stride, padding, 1, ceil_mode,
                                                                  count_include_pad)) {}

        tensor<T> forward(const tensor<T>& x) { return functional::avg_pool3d<B>(x, options_); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        private:
        cognitive::pool_options<3> options_;
    };
}
