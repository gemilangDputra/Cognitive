#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <cognitive/tensor/core.hpp>
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/layout.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image/convert.hpp
 * @brief Images to tensors and back, with the layout (HWC or CHW), the element type and the
 *        normalisation of your choice: `to_tensor`, `from_tensor`, `to_batch`, `from_batch`.
 *
 *     using namespace cognitive::vision;
 *     tensor<float> hwc = to_tensor(img);                                   // (h, w, c), the default
 *     tensor<float> chw = to_tensor(img, {.layout = image_layout::chw});    // (c, h, w)
 *     tensor<float> net = to_tensor(img, {.layout = image_layout::chw, .scale = 1.0 / 255,
 *                                         .mean = {0.485f, 0.456f, 0.406f}, .std = {0.229f, 0.224f, 0.225f}});
 *     image back = from_tensor(net, same_options);                          // undoes it
 *     tensor<float> batch = to_batch<float>(images, {.layout = image_layout::chw});   // (n, c, h, w)
 *
 * `to_tensor` always returns a *new dense* tensor (row-major in the layout asked). To look at the pixels
 * of an image without copying use `image::as_tensor`, which is a view.
 * Element types: `float`, `double` and `std::uint8_t` (rounded, clamped to [0, 255]).
 * Errors: E0927 (wrong tensor shape for the layout), E0928 (mean / std need one value per channel),
 * E0907 (scale or a std value is not positive), E0904 / E0903 (images of a batch differ), E0931 (empty batch).
 */

namespace cognitive::vision {
    /// The pixels of `img` as a new dense tensor: (pixel * scale - mean) / std, in the layout and element
    /// type asked.
    template<class T = float>
    tensor<T> to_tensor(const image& img, const tensor_options& options = {});

    /// The inverse: a 2-d tensor (height, width), or a 3-d tensor in the layout of `options` (HWC or CHW),
    /// becomes an image: pixel = (tensor * std + mean) / scale. A float HWC tensor without normalisation shares
    /// its memory when it is dense (like `image::from_tensor`).
    template<class T = float>
    image from_tensor(const tensor<T>& values, const tensor_options& options = {});

    /// Stacks the images (all the same height, width and channels) into one tensor: (n, h, w, c) or
    /// (n, c, h, w).
    template<class T = float>
    tensor<T> to_batch(std::span<const image> images, const tensor_options& options = {});

    /// Splits a 4-d batch tensor (n, h, w, c) or (n, c, h, w) back into `n` images.
    template<class T = float>
    std::vector<image> from_batch(const tensor<T>& batch, const tensor_options& options = {});

    extern template tensor<float> to_tensor<float>(const image&, const tensor_options&);
    extern template tensor<double> to_tensor<double>(const image&, const tensor_options&);
    extern template tensor<std::uint8_t> to_tensor<std::uint8_t>(const image&, const tensor_options&);
    extern template image from_tensor<float>(const tensor<float>&, const tensor_options&);
    extern template image from_tensor<double>(const tensor<double>&, const tensor_options&);
    extern template image from_tensor<std::uint8_t>(const tensor<std::uint8_t>&, const tensor_options&);
    extern template tensor<float> to_batch<float>(std::span<const image>, const tensor_options&);
    extern template tensor<double> to_batch<double>(std::span<const image>, const tensor_options&);
    extern template tensor<std::uint8_t> to_batch<std::uint8_t>(std::span<const image>, const tensor_options&);
    extern template std::vector<image> from_batch<float>(const tensor<float>&, const tensor_options&);
    extern template std::vector<image> from_batch<double>(const tensor<double>&, const tensor_options&);
    extern template std::vector<image> from_batch<std::uint8_t>(const tensor<std::uint8_t>&, const tensor_options&);
}
