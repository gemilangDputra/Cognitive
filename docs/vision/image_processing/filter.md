# Linear Filtering

Namespace: `cognitive::vision::filter`. Headers: `<cognitive_vision/image_processing/filter/linear.hpp>`, `<cognitive_vision/image_processing/filter/kernel.hpp>`.

Filtering with custom kernels. Kernels are applied as correlation (not flipped).

## filter_2d

```cpp
image filter_2d(const image& img, const tensor<float>& kernel,
                border_mode border = border_mode::reflect, float border_value = 0.0f);
```

2-D kernel with odd height and width.

## filter_separable

```cpp
image filter_separable(const image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y,
                       border_mode border = border_mode::reflect, float border_value = 0.0f);
```

Two 1-D passes; odd lengths.

## gaussian_kernel

```cpp
tensor<float> gaussian_kernel(std::size_t ksize, double sigma = 0.0);
```

Normalized 1-D Gaussian.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
cognitive::tensor<float> sharpen({{0.f, -1.f, 0.f}, {-1.f, 5.f, -1.f}, {0.f, -1.f, 0.f}});
auto out = vision::filter::filter_2d(img, sharpen);
```

## Notes

- Output may leave `[0, 255]`.
- `_inplace` forms exist for both filters.

## See also

[Vision index](../index.md), [Image](../image.md)
