# Cognitive Vision

Images and video for Cognitive. Every picture is a `cognitive::tensor`, so image
mathematics is tensor mathematics.

```bash
cmake -B build -DCOGNITIVE_USE_VISION=ON
cmake --build build
```

```cmake
target_link_libraries(my_app PRIVATE cognitive::vision)
```

```cpp
#include <cognitive_vision/image_processing/filter/blur.hpp>   // one header, no umbrella needed
using namespace cognitive::vision;                             // image, border_mode, load / save, to_tensor
// the operations are in their family: filter::gaussian_blur, edge::canny, geometry::resize ...
```

## Namespaces

| Namespace | Folder | Content |
|---|---|---|
| `vision` | `image/` | `image`, `border_mode`, `pad`, `load_image`, `save_image`, `image_layout`, `to_tensor`, `from_tensor` |
| `vision::color` | `image_processing/color/` | grayscale, HSV, invert, brightness / contrast, clamp |
| `vision::geometry` | `image_processing/geometry/` | resize, rotate, translate, flip, crop, warps, matrices |
| `vision::filter` | `image_processing/filter/` | kernels, `filter_2d`, box / Gaussian / median / bilateral blur |
| `vision::edge` | `image_processing/edge/` | Sobel, Scharr, Laplacian (+ of Gaussian), gradient magnitude / direction, Canny |
| `vision::feature` | `image_processing/feature/` | Harris, Shi-Tomasi, Hough lines / segments / circles |
| `vision::segmentation` | `image_processing/segmentation/` | threshold, colour range, mask, k-means |
| `vision::morphology` | `image_processing/morphology/` | erode, dilate, open, close |
| `vision::video` | `video/` | `pixel_format`, `video_frame`, `video_reader` |

Beware: `cognitive::geometry` is also a struct of the core. With `using namespace cognitive;` write
`vision::geometry::resize(...)`, not `geometry::resize(...)`. Code that wants the old flat names includes
`<cognitive_vision/flat.hpp>`, which brings every family into `cognitive::vision`.

Every header includes exactly what it uses, so each one works on its own. Only if you want
everything at once, `<cognitive_vision/cognitive_vision.hpp>` includes all of them.

The module is the directory `include/cognitive_vision/`: the headers are in folders by
responsibility (`image/`, `image_processing/<family>/`, `video/`), the sources in `src/` (same
folders) and the tests in `tests_vision/`. Dependencies (FFmpeg, stb_image, spdlog)
are handled by `cmake/modules/Vision.cmake`.

## Quick start

```cpp
image picture = load_image("photo.jpg");                 // float tensor (h, w, 3), 0..255

image small   = geometry::resize(picture, 240, 320);     // free function ...
image turned  = small.rotate(25, /*expand=*/true);       // ... or member: the same
image smooth  = filter::gaussian_blur(turned, 5, 1.2);
image edges   = edge::canny(smooth, 50, 150);            // mask: 255 on edges
smooth.invert_inplace().box_blur_inplace(3);             // in place: the pixels of `smooth` change
save_image(edges, "edges.png");

auto corners = smooth.harris_corners({.max_corners = 50});
auto lines   = feature::hough_lines(edges, {.threshold = 80});
auto circles = feature::hough_circles(picture, 10, 60);

// tensors: HWC by default, CHW (and normalisation) on request
tensor<float> hwc = to_tensor(picture);
tensor<float> net = to_tensor(picture, {.layout = image_layout::chw, .scale = 1.0 / 255,
                                        .mean = {0.485f, 0.456f, 0.406f}, .std = {0.229f, 0.224f, 0.225f}});

// video: every frame is a video_frame; to_image() extracts its picture as an image
video_reader video("clip.mp4");
while (auto frame = video.read()) {
    image pic = frame->to_image();
    image red = segmentation::apply_mask(pic, segmentation::segment_hsv(pic, {.hue_min = 340, .hue_max = 20, .saturation_min = 0.5f}));
}
```

## The image

`vision::image` wraps a `tensor<float>` of shape **(height, width, channels)**, row-major,
values on the **0 to 255** scale (filters may leave that range: a Sobel derivative is
signed). `img.data()` is the tensor, so `img.data().sum()`, `img.data() * 0.5f`, views,
`matmul`... all work. Like `tensor`, an `image` is a handle: copies share pixels,
`clone()` is the deep copy. An image is never empty.

- **Mask**: a 1-channel image with 255 (selected) or 0.
- **HSV image**: hue in degrees [0, 360), saturation and value in [0, 1].
- **Coordinates**: x to the right, y downwards, the centre of the top-left pixel is (0, 0).
- **Angles**: degrees, positive = counter-clockwise on screen.

## What is in it

| Header | Namespace | Functions |
|---|---|---|
| `image/image.hpp` | `vision` | `image` (+ members of every operation), `from_tensor`, `from_u8`, `to_u8`, `plane`, `clone`, `as_tensor`, `to_tensor`, `assign_tensor` |
| `image/border_mode.hpp`, `border.hpp` | `vision` | `border_mode` (`constant`, `replicate`, `reflect`), `pad` |
| `image/layout.hpp`, `convert.hpp` | `vision` | `image_layout` (`hwc`, `chw`), `tensor_options`, `to_tensor<T>`, `from_tensor<T>`, `to_batch`, `from_batch` |
| `image/io.hpp` | `vision` | `load_image`, `save_image` (PNG, JPEG, BMP, TGA) |
| `color/color_space.hpp` | `color` | `to_grayscale`, `gray_to_rgb`, `rgb_to_hsv`, `hsv_to_rgb` |
| `color/intensity.hpp` | `color` | `invert`, `adjust_brightness_contrast`, `clamp_pixels` |
| `geometry/interpolation.hpp`, `matrix.hpp`, `warp.hpp` | `geometry` | `interpolation`, `point`, `rotation_matrix`, `affine_transform`, `perspective_transform`, `warp_affine`, `warp_perspective` |
| `geometry/resize.hpp`, `rotate.hpp`, `translate.hpp`, `flip.hpp`, `crop.hpp` | `geometry` | `resize`, `scale`, `rotate`, `rotate90`, `translate`, `flip_horizontal`, `flip_vertical`, `crop` |
| `filter/kernel.hpp`, `linear.hpp`, `blur.hpp` | `filter` | `gaussian_kernel`, `filter_2d`, `filter_separable`, `box_blur`, `gaussian_blur`, `median_blur`, `bilateral_filter` |
| `edge/derivative.hpp` | `edge` | `sobel_x/y`, `scharr_x/y`, `laplacian` (4 or 8 neighbours), `laplacian_of_gaussian`, `gradient_magnitude`, `gradient_direction`, `sobel`, `scharr` |
| `edge/canny.hpp` | `edge` | `canny` |
| `feature/harris.hpp` | `feature` | `harris_response`, `shi_tomasi_response`, `harris_corners`, `shi_tomasi_corners` |
| `feature/hough.hpp` | `feature` | `hough_lines`, `hough_segments`, `hough_circles` |
| `segmentation/threshold.hpp`, `color_range.hpp`, `mask.hpp`, `kmeans.hpp` | `segmentation` | `threshold` (5 types), `otsu_threshold`, `in_range`, `segment_hsv`, `apply_mask`, `kmeans_segment` |
| `morphology/morphology.hpp` | `morphology` | `erode`, `dilate`, `morphology_open`, `morphology_close` |
| `video/*.hpp` | `video` | `pixel_format`, `video_frame` (`to_image`, `from_image`), `video_reader`, `read_video_frame` (FFmpeg) |

### Three ways to call an operation

```cpp
image b = filter::gaussian_blur(img, 5, 1.2);   // free function: the operation itself
image b = img.gaussian_blur(5, 1.2);             // member: forwards to it (needs only image.hpp)
img.gaussian_blur_inplace(5, 1.2);               // in place: returns `img`, so calls chain
```

An in-place form exists wherever the result has the size and channel count of the input (colour
conversions between 3-channel spaces, intensity, flips, `rotate` without `expand`, `translate`, all filters,
derivatives, `threshold`, `apply_mask`, morphology). It writes into the **existing pixel buffer**, so every
copy of the handle sees the change; pointwise operations (`invert`, `adjust_brightness_contrast`,
`clamp_pixels`, `threshold`) need no temporary, the others compute into one first. Operations that change the
size or the channels (`resize`, `crop`, `to_grayscale`, `canny`, `in_range`, ...) have no in-place form:
write `img = img.resize(...)`.

### Tensors: HWC and CHW

| | |
|---|---|
| `img.as_tensor(layout)` | a **view** (no copy, writes reach the image); CHW is a permuted, non-dense view |
| `img.to_tensor(options)` / `to_tensor<T>(img, options)` | a **new dense** tensor; `T` is `float`, `double` or `std::uint8_t` |
| `image::from_tensor(t, layout)` / `from_tensor<T>(t, options)` | tensor to image (2-d, HWC or CHW) |
| `img.assign_tensor(t, layout)` | writes a tensor into the pixels of an existing image |
| `to_batch<T>(images, options)` / `from_batch<T>` | (n, h, w, c) or (n, c, h, w) |

`tensor_options{.layout, .scale, .mean, .std}` computes `(pixel * scale - mean) / std`; `from_tensor` undoes it.

### Where tensors are used

- **Transforms**: matrices are `tensor<double>` (2x3 affine, 3x3 perspective). `perspective_transform`
  solves the 8x8 system with `tensor::solve`; the warps invert the matrix with `tensor::inv()` and
  compute the source coordinates of a band of rows with tensor arithmetic (broadcasting).
- **Filters**: `filter_2d`, `filter_separable`, `gaussian_blur`, `box_blur`, Sobel, Scharr, Laplacian,
  erosion and dilation are sums / minima / maxima of shifted *views* of the padded image.
  `bilateral_filter` is the same idea with per-neighbour weights from `exp`, `abs` and `sum`.
- **Colour**: grayscale is one `matmul` of (pixels, 3) with the luma weights; `in_range`, `apply_mask`,
  `invert`, brightness / contrast are tensor expressions; `kmeans_segment` computes the distances of
  all pixels to all centres as one broadcast expression and takes `argmin`.
- **Raw loops** are used where the work is data movement or needs per-pixel logic: `pad`, sampling
  (gather) in the warps, `median_blur` (a sort per pixel), HSV conversion, Canny's non-maximum
  suppression and hysteresis, histogram work in `otsu_threshold`.

## Things to know

- `resize` takes samples at pixel centres but does **not** average areas: blur first
  (`gaussian_blur`) before a large reduction to avoid aliasing.
- Filters use `border_mode::reflect` by default; `resize` and `erode` / `dilate` repeat the edge pixel.
- `canny` does not smooth: call `gaussian_blur` first on noisy input. Thresholds are on the
  `|gx| + |gy|` scale of 0..255 pictures (or the L2 norm with `l2_gradient = true`).
- `video_reader` delivers `rgb24` frames; `frame_count()` is what the container announces or an
  estimate, only `read()` returning an empty value marks the real end.
- Build in Release for speed. On a 640x480 RGB picture (Release, one machine): resize 3 ms, Gaussian
  5x5 19 ms, median 3x3 21 ms, Canny 16 ms, bilateral (diameter 5) 78 ms, k-means (5 clusters,
  10 iterations) 150 ms.

## Errors

Errors use the 9xx block of the log catalog (`include/cognitive/log/codes.hpp`), e.g. `E0903`
(wrong channel count), `E0906` (kernel size must be odd), `E0911` (singular transform), `E0918`
(image file cannot be read), `E0921` (video cannot be opened). New: `E0927` (tensor shape does not fit the layout), `E0928` (mean / std need one value per channel), `E0929` (bad radius range), `E0930` (in-place result of another size), `E0931` (empty batch). Warnings: `E0924` (kernel larger
than the image), `E0925` (more clusters than pixels).

## Tests and examples

The vision tests live in `tests_vision/` and the example in `examples_vision/` at the project
root, apart from the core `tests/` and `examples/`. They are switched by
`COGNITIVE_BUILD_VISION_TESTS` and `COGNITIVE_BUILD_VISION_EXAMPLES` and are skipped when
`COGNITIVE_USE_VISION` is OFF. `cognitive_vision_demo` writes a few pictures to a folder.


```bash
cmake -B build -DCOGNITIVE_USE_VISION=ON -DCOGNITIVE_BUILD_VISION_TESTS=ON
cmake --build build
ctest --test-dir build -R vision        # only the vision tests
```

`vision_feature`, `vision_convert` and `vision_methods` cover the detectors, the tensor conversions and the member / in-place forms. `vision_video` creates a short clip with the `ffmpeg` command line (`lavfi testsrc`) and skips the
decoding part when the command line is not available. `cognitive_vision_header_check` compiles every
vision header on its own, twice, and `cognitive_vision_standalone_check` builds one small program per
header that includes only that header, so a header cannot depend on an umbrella.
