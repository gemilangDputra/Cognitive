# Segmentation

Namespace: `cognitive::vision::segmentation`. Headers: `<cognitive_vision/image_processing/segmentation/threshold.hpp>` and the other headers in `segmentation/` (`<cognitive_vision/image_processing/segmentation/*.hpp>`.

A mask is a 1-channel image with 255 for selected pixels and 0 elsewhere.

## threshold

```cpp
image threshold(const image& img, double thresh, double max_value = 255.0,
                threshold_type type = threshold_type::binary);
```

Types: `binary`, `binary_inv`, `trunc`, `to_zero`, `to_zero_inv`.

## otsu_threshold

```cpp
double otsu_threshold(const image& gray);
```

Returns the threshold value for a 1-channel image.

## in_range

```cpp
image in_range(const image& img, const std::vector<float>& lower, const std::vector<float>& upper);
```

One bound per channel.

## segment_hsv

```cpp
image segment_hsv(const image& rgb, const hsv_range& range);
```

`hsv_range`: `hue_min/max`, `saturation_min/max`, `value_min/max`. `hue_min > hue_max` wraps around 360.

## apply_mask

```cpp
image apply_mask(const image& img, const image& mask);
```

Multiplies by the mask clamped to `[0, 1]`.

## kmeans_segment

```cpp
kmeans_result kmeans_segment(const image& img, std::size_t clusters,
                             std::size_t iterations = 20, std::uint32_t seed = 0);
```

Returns `segmented`, `labels` `(height, width)` and `centers` `(clusters, channels)`.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
auto gray = vision::color::to_grayscale(img);
auto mask = vision::segmentation::threshold(gray, vision::segmentation::otsu_threshold(gray));
```

## Notes

- Include `color_space.hpp` for `to_grayscale`.
- `_inplace` forms exist for `threshold` and `apply_mask`.

## See also

[Vision index](../index.md), [Image](../image.md)
