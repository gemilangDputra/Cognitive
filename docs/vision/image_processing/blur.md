# Blur

Namespace: `cognitive::vision::filter`. Headers: `<cognitive_vision/image_processing/filter/blur.hpp>`.

Smoothing filters. Channels are processed separately, except in the bilateral weights.

## box_blur

```cpp
image box_blur(const image& img, std::size_t ksize, border_mode border = border_mode::reflect);
```

Window mean.

## gaussian_blur

```cpp
image gaussian_blur(const image& img, std::size_t ksize, double sigma = 0.0,
                    border_mode border = border_mode::reflect);
```

`ksize = 0` derives the size from `sigma`; `sigma <= 0` derives it from `ksize`. Both zero is an error.

## median_blur

```cpp
image median_blur(const image& img, std::size_t ksize);
```

Removes salt-and-pepper noise; reflected borders.

## bilateral_filter

```cpp
image bilateral_filter(const image& img, std::size_t diameter = 5, double sigma_color = 50.0,
                       double sigma_space = 50.0, border_mode border = border_mode::reflect);
```

Edge-preserving smoothing. Both sigmas must be positive; `diameter = 0` derives it from `sigma_space`.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
auto soft = vision::filter::gaussian_blur(img, 5, 1.2);
```

## Notes

- Window sizes must be odd.
- Each has an `_inplace` form.

## See also

[Vision index](../index.md), [Image](../image.md)
