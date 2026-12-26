#pragma once

/**
 * @file data/layout.hpp
 * @brief Where the batch dimension of a tensor sits: `batch_layout`.
 *
 *   columns      the samples are columns.
 *                  one sample  {features, 1}        a batch  {features, N}
 *                  class scores {classes, N}        classes are dimension 0
 *   batch_first  the samples are the leading dimension.
 *                  one sample  {features...}        a batch  {N, features...}
 *                  class scores {N, classes}        classes are the last dimension
 *
 * `columns` is what `nn::linear` and the `trainer` did before and stays the default.
 * `batch_first` is what the convolution layers take ({N, C, ...}), so a model that mixes them
 * (convolution, `nn::flatten`, `nn::linear`) is built and trained in `batch_first`:
 *
 *     using data::batch_layout;
 *     nn::sequential model{nn::conv2d<float>(1, 8, 3), nn::relu<float>{}, nn::flatten<float>{},
 *                          nn::linear<float>(8 * 6 * 6, 10, batch_layout::batch_first), nn::softmax<float>(-1)};
 *     nn::trainer trainer(model, loss, opt, batch_layout::batch_first);
 *
 * The layout is an argument of the layers and of the trainer that depend on it, and it is not checked
 * across them: every one must be given the same value.
 */

namespace cognitive::learn::data {
    enum class batch_layout { columns, batch_first };
}
