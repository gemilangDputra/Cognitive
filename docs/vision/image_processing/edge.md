# Edge Detection and Derivatives

Namespace: `cognitive::vision::edge`. Headers: `<cognitive_vision/image_processing/edge/derivative.hpp>`, `<cognitive_vision/image_processing/edge/canny.hpp>`.

Derivative outputs are signed and can exceed 255.

## Directional derivatives

```cpp
image sobel_x(const image& img, border_mode border = border_mode::reflect);
image sobel_y(const image& img, border_mode border = border_mode::reflect);
image scharr_x(const image& img, border_mode border = border_mode::reflect);
image scharr_y(const image& img, border_mode border = border_mode::reflect);
```

3×3 derivatives.

## sobel / scharr

```cpp
image sobel(const image& img, border_mode border = border_mode::reflect);
image scharr(const image& img, border_mode border = border_mode::reflect);
```

Gradient magnitude.

## laplacian

```cpp
image laplacian(const image& img, border_mode border = border_mode::reflect);
image laplacian(const image& img, laplacian_kernel kind, border_mode border = border_mode::reflect);
```

`laplacian_kernel::four_neighbour` or `eight_neighbour`.

## laplacian_of_gaussian

```cpp
image laplacian_of_gaussian(const image& img, std::size_t ksize = 0, double sigma = 1.4, border_mode border = border_mode::reflect);
```

Gaussian smoothing followed by the Laplacian.

## gradient_magnitude / gradient_direction

```cpp
image gradient_magnitude(const image& gx, const image& gy);
image gradient_direction(const image& gx, const image& gy);
```

Direction is in degrees `(-180, 180]`; 90 points down.

## canny

```cpp
image canny(const image& img, double low_threshold, double high_threshold, bool l2_gradient = false);
```

Canny edge detector.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
auto gray = vision::color::to_grayscale(img);
auto edges = vision::edge::canny(gray, 50, 150);
```

## Notes

- Include `color_space.hpp` for `to_grayscale`.
- Smooth noisy images first.

## See also

[Vision index](../index.md), [Image](../image.md)
