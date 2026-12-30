# Geometric Transforms

Namespace: `cognitive::vision::geometry`. Headers: `<cognitive_vision/image_processing/geometry/resize.hpp>` and the other headers in `geometry/` (`<cognitive_vision/image_processing/geometry/*.hpp>`.

`interpolation` is `nearest`, `bilinear` or `bicubic`. Positive angles turn counter-clockwise.

## resize / scale

```cpp
image resize(const image& img, std::size_t height, std::size_t width, interpolation method = interpolation::bilinear);
image scale(const image& img, double fx, double fy, interpolation method = interpolation::bilinear);
image scale(const image& img, double factor, interpolation method = interpolation::bilinear);
```

Blur before large reductions to avoid aliasing.

## rotate / rotate90

```cpp
image rotate(const image& img, double degrees, bool expand = false, interpolation method = interpolation::bilinear,
             border_mode border = border_mode::constant, float border_value = 0.0f);
image rotate90(const image& img, int quarter_turns = 1);
```

`expand` keeps all corners.

## translate

```cpp
image translate(const image& img, double dx, double dy, interpolation method = interpolation::bilinear,
                border_mode border = border_mode::constant, float border_value = 0.0f);
```

Positive values move right and down.

## crop / flip

```cpp
image crop(const image& img, std::size_t y, std::size_t x, std::size_t height, std::size_t width);
image flip_horizontal(const image& img);
image flip_vertical(const image& img);
```

`crop` returns a copy; the region must be inside the image.

## Transform matrices

```cpp
tensor<double> rotation_matrix(point center, double degrees, double scale = 1.0);
tensor<double> affine_transform(const std::array<point, 3>& src, const std::array<point, 3>& dst);
tensor<double> perspective_transform(const std::array<point, 4>& src, const std::array<point, 4>& dst);
```

Map source to destination; `point{x, y}`.

## warp_affine / warp_perspective

```cpp
image warp_affine(const image& img, const tensor<double>& matrix, std::size_t out_height,
                  std::size_t out_width, interpolation method = interpolation::bilinear,
                  border_mode border = border_mode::constant, float border_value = 0.0f);
// warp_perspective: same parameters, 3x3 matrix
```

Apply a 2×3 or 3×3 matrix.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
auto small = vision::geometry::resize(img, 120, 160);
auto m = vision::geometry::rotation_matrix({80.0, 60.0}, 30.0);
auto warped = vision::geometry::warp_affine(img, m, img.height(), img.width());
```

## Notes

- `_inplace` forms exist for rotate, translate and flips.

## See also

[Vision index](../index.md), [Image](../image.md)
