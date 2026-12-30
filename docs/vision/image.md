# Image

Header: `<cognitive_vision/image/image.hpp>`.

`vision::image` is a `tensor<float>` of shape `(height, width, channels)`, nominally 0–255. Channels are usually 1 (gray or mask), 3 (RGB) or 4 (RGBA). Copying shares pixels; `clone()` copies them.

## Construction

```cpp
image(std::size_t height, std::size_t width, std::size_t channels = 3);
static image full(height, width, channels, float value);
static image from_tensor(tensor<float> pixels, image_layout layout = image_layout::hwc);
static image from_u8(std::span<const std::uint8_t> samples, height, width, channels);
```

## Access

| Member | Result |
|---|---|
| `height()`, `width()`, `channels()`, `size()` | Dimensions |
| `data()` | The pixel tensor |
| `at(y, x, channel = 0)` | One sample |
| `plane(channel)` | `(height, width)` view |
| `to_u8()` | Rounded, clamped bytes |
| `as_tensor(layout)` | View in HWC or CHW |
| `to_tensor(options)` | New dense tensor |
| `assign_tensor(pixels, layout)` | Write a tensor into the image |

## Tensor conversion

Header `<cognitive_vision/image/convert.hpp>`: `to_tensor<T>`, `from_tensor<T>`, `to_batch<T>`, `from_batch<T>` with `T` equal to `float`, `double` or `std::uint8_t`.

`tensor_options{layout, scale, mean, std}` computes `(pixel * scale - mean) / std`.

```cpp
cognitive::vision::image img(32, 32, 3);
auto chw = cognitive::vision::to_tensor(img, {.layout = cognitive::vision::image_layout::chw,
                                              .scale = 1.0 / 255});   // (3, 32, 32)
```

## Padding

```cpp
image pad(const image& img, top, bottom, left, right, border_mode mode = border_mode::constant, float value = 0.0f);
image pad(const image& img, std::size_t amount, border_mode mode = border_mode::constant, float value = 0.0f);
```

`border_mode` is `constant`, `replicate` or `reflect`.

## Member operations

Image processing functions are also members (`img.gaussian_blur(5)`), many with an `_inplace` form. See the [operation pages](index.md#image-processing).
