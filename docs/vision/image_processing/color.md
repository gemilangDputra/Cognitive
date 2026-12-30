# Color and Intensity

Namespace: `cognitive::vision::color`. Headers: `<cognitive_vision/image_processing/color/color_space.hpp>`, `<cognitive_vision/image_processing/color/intensity.hpp>`.

Color images are RGB on a 0–255 scale. HSV uses hue in degrees `[0, 360)` and saturation and value in `[0, 1]`.

## to_grayscale

```cpp
image to_grayscale(const image& img);
```

Luma `0.299R + 0.587G + 0.114B`; alpha is ignored. A 1-channel image is copied.

## gray_to_rgb

```cpp
image gray_to_rgb(const image& img);
```

Repeats one channel into three.

## rgb_to_hsv / hsv_to_rgb

```cpp
image rgb_to_hsv(const image& img);
image hsv_to_rgb(const image& img);
```

Convert between color spaces.

## invert

```cpp
image invert(const image& img);
```

`255 - x`.

## adjust_brightness_contrast

```cpp
image adjust_brightness_contrast(const image& img, float contrast = 1.0f, float brightness = 0.0f);
```

`contrast * x + brightness`, clamped to `[0, 255]`.

## clamp_pixels

```cpp
image clamp_pixels(const image& img, float low = 0.0f, float high = 255.0f);
```

Limits every sample.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
auto gray = vision::color::to_grayscale(img);
auto bright = vision::color::adjust_brightness_contrast(img, 1.2f, 10.0f);
```

## Notes

- `_inplace` forms exist for HSV conversions, `invert`, brightness/contrast and clamping.
- HSV images are for computation, not for saving.

## See also

[Vision index](../index.md), [Image](../image.md)
