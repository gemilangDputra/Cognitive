# Cognitive Vision

New to the module? Start with [Get Started with Cognitive Vision](cognitive_vision/get-started.md).

Images and video for Cognitive. Every picture is a `cognitive::tensor`, so image mathematics is
tensor mathematics: a filter is a sum of shifted views, a colour conversion is a `matmul`, and you can
always drop down to the tensor when a function is not enough.

- [Requirements and build](#requirements-and-build)
- [Concepts](#concepts)
- [Namespaces and headers](#namespaces-and-headers)
- [Loading and saving images](#loading-and-saving-images)
- [Operations](#operations)
- [Tensors: HWC, CHW and normalisation](#tensors-hwc-chw-and-normalisation)
- [Video](#video)
- [Errors](#errors)
- [Things to know](#things-to-know)
- [Tests and examples](#tests-and-examples)

## Requirements and build

| Dependency | Needed for |
|---|---|
| C++20 compiler, CMake >= 3.18 | everything |
| spdlog | logging (as for the core library) |
| stb_image | `load_image`, `save_image` |
| FFmpeg (libavformat, libavcodec, libavutil, libswscale) | `video_reader`, `video_writer`, `load_video`, `save_video` |

Switch the module on with CMake:

```bash
cmake -S . -B build -DCOGNITIVE_USE_VISION=ON
cmake --build build
```

Or with the build script (see [BUILD.md](BUILD.md)). FFmpeg and stb_image can be installed for
you, or you can point to your own copies:

```bash
./build.sh --use-dependency vision --try-install ffmpeg,stb_image
./build.sh --use-dependency vision --dependency-root ffmpeg=/opt/ffmpeg
```

In your own project, with Cognitive added as a subdirectory or through FetchContent:

```cmake
set(COGNITIVE_USE_VISION ON)
add_subdirectory(cognitive)
target_link_libraries(my_app PRIVATE cognitive::vision)
```

```cpp
#include <cognitive_vision/cognitive_vision.hpp>   // everything, or one header per operation (see below)
```

The module is the directory `include/cognitive_vision/`. Its headers are grouped by responsibility
(`image/`, `image_processing/<family>/`, `video/`), its sources live in `src/` in the same folders, and its
tests are in `tests_vision/`. CMake logic for it is in `cmake/modules/Vision.cmake`.

## Concepts

**The image.** `vision::image` wraps a `tensor<float>` of shape **(height, width, channels)**, row-major,
on the **0 to 255** scale. Filters may leave that range: a Sobel derivative is signed. `img.data()` returns
the tensor, so `img.data().sum()`, `img.data() * 0.5f`, views and `matmul` all work on pixels. An image is a
handle like a tensor: copies share pixels, and `clone()` makes a deep copy. An image is never empty
(error E0901 if you try to create one).

**Masks.** A mask is a 1-channel image with 255 (selected) or 0 (not selected). `in_range`, `threshold`,
`canny`, `segment_hsv` produce masks; `apply_mask` and `morphology` consume them.

**HSV.** `rgb_to_hsv` gives hue in degrees in [0, 360), saturation and value in [0, 1]. The `hsv_range` used by
`segment_hsv` takes the same units. A hue range that wraps around (for example red: 340 to 20) is allowed.

**Coordinates and angles.** x goes to the right, y goes down, and the centre of the top-left pixel is (0, 0).
Angles are in degrees, positive counter-clockwise on screen.

**Border modes.** Operations that look outside the image take a `border_mode`:

| Mode | Outside pixels |
|---|---|
| `constant` | a fixed value (0 by default) |
| `replicate` | the edge pixel repeats: `aaa|abcdefgh|hhh` |
| `reflect` | mirrored without repeating the edge (OpenCV "reflect 101"): `dcb|abcdefgh|gfe` |

Filters default to `reflect`. `resize`, `erode` and `dilate` repeat the edge pixel.

## Namespaces and headers

| Namespace | Folder | Content |
|---|---|---|
| `vision` | `image/` | `image`, `border_mode`, `pad`, `load_image`, `save_image`, `image_layout`, `tensor_options`, `to_tensor`, `from_tensor`, `to_batch`, `from_batch` |
| `vision::color` | `image_processing/color/` | grayscale, RGB/HSV, invert, brightness and contrast, clamp |
| `vision::geometry` | `image_processing/geometry/` | resize, scale, rotate, rotate90, translate, flip, crop, affine and perspective warps, matrices |
| `vision::filter` | `image_processing/filter/` | kernels, `filter_2d`, `filter_separable`, box, Gaussian, median and bilateral blur |
| `vision::edge` | `image_processing/edge/` | Sobel, Scharr, Laplacian (and of Gaussian), gradient magnitude and direction, Canny |
| `vision::feature` | `image_processing/feature/` | Harris and Shi-Tomasi corners, Hough lines, segments and circles |
| `vision::segmentation` | `image_processing/segmentation/` | threshold, Otsu, `in_range`, `segment_hsv`, `apply_mask`, k-means |
| `vision::morphology` | `image_processing/morphology/` | erode, dilate, open, close |
| `vision::video` | `video/` | `pixel_format`, `video_frame`, `video_reader`, `video_options`, `video_writer`, `load_options`, `load_video`, `save_video` |

**Name clash.** `cognitive::geometry` is also a struct of the core library. With `using namespace cognitive;`
write `vision::geometry::resize(...)` to be explicit. The flat names of the old API are available if you
include `<cognitive_vision/flat.hpp>`, which brings every family into `cognitive::vision`.

**Headers.** Every header includes exactly what it uses and compiles on its own. Include the one you need
(`<cognitive_vision/image_processing/filter/blur.hpp>`), or `<cognitive_vision/cognitive_vision.hpp>` for
everything.

## Loading and saving images

```cpp
image rgb  = load_image("photo.jpg");          // channels as in the file: 1, 3 or 4
image gray = load_image("photo.png", 1);       // force 1 channel (3 and 4 are converted too)
save_image(gray, "out.png");                   // format from the extension
save_image(rgb,  "out.jpg", 95);               // JPEG quality 1 to 100
```

- Formats: PNG, JPEG (`.jpg`, `.jpeg`), BMP, TGA.
- `load_image` with a `channels` value other than 0, 1, 3 or 4 is an error (E0903). A gray+alpha file loaded
  with `channels = 0` becomes RGBA.
- A file that cannot be read or decoded is E0918. A failed save is E0919; an unsupported format is E0920.
- `save_image` rounds and clamps samples to [0, 255] and accepts 1, 3 or 4 channels.

## Operations

Each operation exists in three forms, shown for `gaussian_blur`:

```cpp
image b = filter::gaussian_blur(img, 5, 1.2);   // free function: the operation itself
image b = img.gaussian_blur(5, 1.2);             // member: forwards to the free function
img.gaussian_blur_inplace(5, 1.2);               // in place: returns `img`, so calls chain
```

The in-place form exists wherever the result has the same size and channel count as the input (colour
conversions between 3-channel spaces, intensity changes, flips, `rotate` without `expand`, `translate`, all
filters and derivatives, `threshold`, `apply_mask`, morphology). It writes into the **existing pixel buffer**,
so every copy of the handle sees the change. Pointwise operations (`invert`, brightness/contrast,
`clamp_pixels`, `threshold`) need no temporary; the others compute into one first.

Operations that change the size or the number of channels (`resize`, `crop`, `to_grayscale`, `canny`,
`in_range`, ...) have no in-place form. Write `img = img.resize(...)` instead. Changing the size in place is
error E0930.

### Colour (`color`)

| Function | What it does |
|---|---|
| `to_grayscale(img)` | luma from RGB (one channel out) |
| `gray_to_rgb(img)` | repeats a gray channel into three |
| `rgb_to_hsv(img)`, `hsv_to_rgb(img)` | colour space conversion (see [HSV](#concepts)) |
| `invert(img)` | 255 - value |
| `adjust_brightness_contrast(img, contrast = 1, brightness = 0)` | linear change of the samples |
| `clamp_pixels(img, low = 0, high = 255)` | limits the samples |

### Geometry (`geometry`)

| Function | What it does |
|---|---|
| `resize(img, height, width, method = bilinear)` | to an exact size |
| `scale(img, fx, fy)`, `scale(img, factor)` | by factors |
| `rotate(img, degrees, expand = false, method, border)` | around the centre; `expand` grows the canvas to hold the whole picture |
| `rotate90(img, quarter_turns = 1)` | exact quarter turns |
| `translate(img, dx, dy, method, border)` | shift in pixels |
| `flip_horizontal(img)`, `flip_vertical(img)` | mirror |
| `crop(img, y, x, height, width)` | a region (E0905 if it does not fit) |
| `warp_affine(img, matrix, out_height, out_width)` | 2x3 `tensor<double>` matrix |
| `warp_perspective(img, matrix, out_height, out_width)` | 3x3 `tensor<double>` matrix |
| `rotation_matrix(center, degrees, scale)` | the 2x3 matrix of a rotation |
| `affine_transform(src, dst)` | the 2x3 matrix that maps three points to three points |
| `perspective_transform(src, dst)` | the 3x3 matrix that maps four points to four points (E0910 / E0911 / E0912 for bad or degenerate points) |

`geometry::interpolation` has `nearest` (fast, blocky), `bilinear` (the default) and `bicubic` (sharper, may overshoot slightly).
Warps invert the matrix with `tensor::inv()` and gather the source pixels of a band of rows at a time.

`resize` samples at pixel centres and does **not** average areas. Blur first (for example `gaussian_blur`)
before a large reduction to avoid aliasing.

### Filters (`filter`)

| Function | What it does |
|---|---|
| `gaussian_kernel(ksize, sigma = 0)` | a normalised Gaussian as `tensor<float>` (sigma 0 derives it from the size) |
| `filter_2d(img, kernel, border, border_value)` | any 2-d kernel |
| `filter_separable(img, kernel_x, kernel_y, border, border_value)` | two 1-d passes, cheaper for separable kernels |
| `box_blur(img, ksize, border)` | mean over a square |
| `gaussian_blur(img, ksize, sigma = 0, border)` | Gaussian blur |
| `median_blur(img, ksize)` | median per neighbourhood (removes salt-and-pepper noise) |
| `bilateral_filter(img, diameter, sigma_color, sigma_space, border)` | edge-preserving smoothing |

Kernel sizes must be odd (E0906). A kernel larger than the image gives warning E0924 and the border mode decides
most of the result.

### Edges (`edge`)

| Function | What it does |
|---|---|
| `sobel_x(img)`, `sobel_y(img)`, `sobel(img)` | first derivatives (signed) |
| `scharr_x(img)`, `scharr_y(img)`, `scharr(img)` | more accurate derivative kernels |
| `laplacian(img)`, `laplacian(img, kind)` | second derivative; `laplacian_kernel::four_neighbour` (default) or `eight_neighbour` |
| `laplacian_of_gaussian(img, ksize, sigma)` | smoothed Laplacian (blob and edge detector) |
| `gradient_magnitude(gx, gy)`, `gradient_direction(gx, gy)` | from two derivative images |
| `canny(img, low, high, l2_gradient = false)` | Canny edge mask |

`canny` does not smooth its input: call `gaussian_blur` first on noisy images. Thresholds are on the scale of
|gx| + |gy| for 0..255 pictures, or on the L2 norm with `l2_gradient = true`. Invalid thresholds are E0914.

### Features (`feature`)

| Function | What it does |
|---|---|
| `harris_response(img, block_size, k)` | Harris corner response image |
| `shi_tomasi_response(img, block_size)` | Shi-Tomasi response image |
| `harris_corners(img, corner_params)`, `shi_tomasi_corners(img, corner_params)` | list of `corner` (position and strength) |
| `hough_lines(edges, hough_line_params)` | lines as `hough_line` (rho, theta, votes) |
| `hough_segments(edges, hough_segment_params)` | finite `line_segment`s |
| `hough_circles(img, min_radius, max_radius, hough_circle_params)` | `circle`s (centre, radius, votes) |

`corner_params.max_corners` keeps the strongest N corners (0 keeps all). The Hough parameters set the minimum
votes (`threshold`) and, for circles, `canny_threshold` (the lower Canny threshold is half of it). Hough
functions take an edge mask, so run `canny` first (`hough_circles` runs the edge detection itself).

### Segmentation (`segmentation`)

| Function | What it does |
|---|---|
| `threshold(img, thresh, max_value = 255, type = binary)` | `threshold_type`: `binary`, `binary_inv`, `trunc`, `to_zero`, `to_zero_inv` |
| `otsu_threshold(gray)` | the threshold that best splits the histogram |
| `in_range(img, lower, upper)` | mask of pixels between per-channel bounds |
| `segment_hsv(rgb, hsv_range)` | mask of a colour range in HSV (hue may wrap) |
| `apply_mask(img, mask)` | keeps the masked pixels, the rest becomes 0 |
| `kmeans_segment(img, clusters, iterations = 20, seed = 0)` | returns `kmeans_result`: the recoloured `segmented` image, `labels` and `centers` |

k-means computes the distances of all pixels to all centres as one broadcast expression and takes the
`argmin`. Asking for more clusters than pixels is warning E0925; a bad cluster count is E0916. `threshold`
ranges are checked too (E0913), and `in_range` / `segment_hsv` report channel mismatches (E0915).

### Morphology (`morphology`)

`erode`, `dilate`, `morphology_open` (erode then dilate) and `morphology_close` (dilate then erode), each with
`ksize` and `iterations`. They work on masks and on grayscale images. Erosion and dilation are minima and
maxima of shifted views of the padded image.

## OpenCL

Configure with `-DCOGNITIVE_USE_VISION=ON -DCOGNITIVE_USE_OPENCL=ON`.

```cpp
namespace v = cognitive::vision;
v::cl_image gpu(img);                                        // upload
auto edges = gpu.gaussian_blur(5, 1.2).canny(60, 180);       // or v::edge::canny(..., 60, 180)
v::image out = edges.download();
```

`cl_image` has the names, parameters, borders and error messages of `vision::image`, both as free functions in the same namespaces and as members, including the `_inplace` forms. An in-place operation writes into the existing buffer when the shape does not change.

| Group | Operations |
|---|---|
| Colour, intensity | `to_grayscale`, `gray_to_rgb`, `rgb_to_hsv`, `hsv_to_rgb`, `invert`, `adjust_brightness_contrast`, `clamp_pixels` |
| Geometry | `pad`, `crop`, `flip_horizontal`, `flip_vertical`, `rotate`, `rotate90`, `translate`, `resize`, `scale`, `warp_affine`, `warp_perspective` |
| Filters | `filter_2d`, `filter_separable`, `box_blur`, `gaussian_blur`, `median_blur`, `bilateral_filter` |
| Edges | Sobel, Scharr, Laplacian, Laplacian of Gaussian, `gradient_magnitude`, `gradient_direction`, `canny` |
| Features | `harris_response`, `shi_tomasi_response`, `harris_corners`, `shi_tomasi_corners`, `hough_lines`, `hough_segments`, `hough_circles` |
| Segmentation | `threshold`, `otsu_threshold`, `in_range`, `segment_hsv`, `apply_mask`, `kmeans_segment` (returns `cl_kmeans_result`; `labels` and `centers` are host tensors) |
| Morphology | `erode`, `dilate`, `morphology_open`, `morphology_close` |

### What still runs on the host

Steps whose result depends on the order of the pixels use the same code as the CPU functions: Canny hysteresis, corner picking, Hough peak and segment extraction, k-means seeding and centre updates, and the Otsu threshold from the histogram (the histogram is counted on the device). These functions therefore read data back.

### Devices without `cl_khr_fp64`

`hough_*` and `kmeans_segment` run the CPU function. `resize`, `scale`, `rotate`, `translate` and the warps compute coordinates in `float`, so some samples differ from the CPU result. `COGNITIVE_VISION_OPENCL_NO_FP64=1` forces these paths, for testing.

### Batches and video frames

`opencl/batch.hpp`:

```cpp
v::cl_image_batch batch(pictures);                  // same size and channel count; one transfer
auto gray = batch.to_grayscale();                   // one kernel run for all pictures
auto soft = gray.map([](const v::cl_image& p) { return p.gaussian_blur(5, 1.2); });
std::vector<v::image> out = soft.download();        // one transfer

v::cl_frame_uploader uploader;                      // not thread safe
v::cl_image gpu = uploader.upload(frame);           // bytes go to the device and become floats there
v::video::video_frame back = v::download_frame(gpu);
```

Decoding and the conversion to RGB stay on the CPU. Only per-sample operations are batched kernels; neighbourhood and geometry operations go through `map`, one picture at a time.

### Speed

A device is not faster for every operation. Transfers cost as much as several cheap operations, so keep a chain of operations on the device. Measure on your hardware:

```bash
examples_vision/benchmark_opencl.sh --size 1920x1080 --size 3840x2160 [--repeat 5] [--filter median] [--csv]
```

`median_blur` uses a sorting kernel up to `ksize` 9 and a selection kernel above that. Large filters use local-memory tiles on devices that are not CPUs; `COGNITIVE_VISION_OPENCL_TILED=1` or `0` forces the choice.

### Kernel file

`vision.cl` is read at run time. It is taken from `COGNITIVE_VISION_OPENCL_KERNEL_DIR` if set, else from where CMake found the library (the source tree, or `<prefix>/include/cognitive_vision/opencl/program` of the installed package), else from the source tree the library was built from. A program built without the CMake package and run elsewhere needs the variable.

There is no autograd; see the [design proposal](cognitive_vision/opencl-autograd-design.md).

## Tensors: HWC, CHW and normalisation

| Call | Result |
|---|---|
| `img.as_tensor(layout)` | a **view**: no copy, writes reach the image. CHW is a permuted, non-dense view |
| `to_tensor<T>(img, options)` / `img.to_tensor(options)` | a **new dense** tensor; `T` is `float`, `double` or `std::uint8_t` |
| `from_tensor<T>(t, options)` / `image::from_tensor(t, layout)` | tensor to image (2-d, HWC or CHW) |
| `img.assign_tensor(t, layout)` | writes a tensor into the pixels of an existing image |
| `to_batch<T>(images, options)` / `from_batch<T>(...)` | (n, h, w, c) or (n, c, h, w) |

`tensor_options` has four fields:

| Field | Meaning |
|---|---|
| `layout` | `image_layout::hwc` (default) or `chw` |
| `scale` | multiplied into every sample first (`1.0 / 255` gives 0..1); must not be 0 |
| `mean` | subtracted per channel after scaling (empty = none, or one value per channel) |
| `std` | divided per channel after that (empty = none, or one value per channel, all > 0) |

The computation is `(pixel * scale - mean) / std`; `from_tensor` with the same options undoes it. Wrong mean or
std sizes are E0928; a tensor whose shape does not fit the layout is E0927.

Where tensors are used in the implementation:

- **Transforms**: the matrices are `tensor<double>`. `perspective_transform` solves an 8x8 system with
  `tensor::solve`, and warps invert the matrix with `tensor::inv()`.
- **Filters**: `filter_2d`, `filter_separable`, the blurs, derivatives, erosion and dilation are sums,
  minima or maxima of shifted views. `bilateral_filter` adds per-neighbour weights from `exp`, `abs` and `sum`.
- **Colour**: grayscale is one `matmul` of (pixels, 3) with the luma weights; `in_range`, `apply_mask`,
  `invert` and brightness/contrast are tensor expressions.
- **Raw loops** remain where the work is data movement or needs per-pixel logic: `pad`, the gather in the
  warps, `median_blur` (a sort per pixel), the HSV conversion, Canny's non-maximum suppression and
  hysteresis, and the histogram in `otsu_threshold`.

## Video

Video is read and written through FFmpeg in the `vision::video` namespace. Frames are converted to images
only when you ask for it, so the same API handles short clips and very long files.

### Reading

```cpp
video::video_reader clip("clip.mp4");
clip.width(); clip.height(); clip.fps(); clip.duration_seconds();
clip.frame_count();          // what the container announces, or an estimate

while (auto frame = clip.read()) {       // video_frame, or nothing at the end
    image pic = frame->to_image();       // float (h, w, c) image on the 0..255 scale
    // frame->index(), frame->timestamp_seconds(), frame->is_key_frame()
}
```

- `read()` decodes the next frame and converts it to `rgb24`. `frame_count()` is not exact for every container;
  only `read()` returning nothing marks the real end.
- `skip()` decodes the next frame and drops it without converting it. It returns false at the end.
- `frames_read()` counts the frames consumed so far.
- A video that cannot be opened is E0921; a decoding failure is E0922.

A `video_frame` stores the packed 8-bit pixels as the decoder gave them (`gray8`, `rgb24` or `rgba32`), plus its
index and time stamp. `video_frame::from_image(img, index, timestamp)` makes a frame from an image (1, 3 or 4
channels, otherwise E0903).

### What the file says: `encode_options()`

`video_reader::encode_options()` (or `read_video_options(path)` without keeping a reader) returns a
`video_options` that describes the file: its frame rate, picture size, bit rate, the encoder of its codec
(empty if FFmpeg has none), and its pixel format when it is an 8-bit one the encoders accept. Quality settings
(`crf`, `qscale`, `preset`) are left unset, so you choose them.

```cpp
auto options = clip.encode_options();   // same fps, size, codec, bit rate as the source
options.crf = 18;                       // quality-based size instead of the source's bit rate
```

### Writing: `video_options`

`video_options` is a plain struct. Set only what you need, with designated initializers:

| Field | Meaning |
|---|---|
| `codec` | encoder name: `"libx264"`, `"libx265"`, `"libvpx-vp9"`, `"libaom-av1"`, `"mpeg4"`, `"mjpeg"`, ... Empty = the container's default (H.264 for .mp4, MPEG-4 for .avi) |
| `container` | muxer name: `"mp4"`, `"matroska"`, `"avi"`, `"webm"`. Empty = from the file extension |
| `fps` | frames per second, default 30. NTSC rates such as 29.97 are kept exact (30000/1001) |
| `crf` | constant quality, 0 to 63 (x264 / x265: 18 to 23 is a good range; lower is better). Overrides `bitrate` |
| `qscale` | quantiser, 1 (best) to 31 (worst), for codecs without `crf` (mpeg4, mpeg2video, mjpeg). Default 4 when neither `crf`, `qscale` nor `bitrate` is set |
| `bitrate` | target bits per second; 0 lets the codec choose. Not used when `crf` is set |
| `preset` | speed / compression trade-off: `ultrafast` ... `veryslow` for x264 / x265 |
| `tune` | encoder tuning: `film`, `animation`, `zerolatency`, ... |
| `profile` | encoder profile: `baseline`, `main`, `high`, ... |
| `pix_fmt` | pixel format of the encoded video. Empty = `yuv420p`, or the first format the encoder supports |
| `gop` | frames between key frames; 0 = codec default |
| `max_b_frames` | largest number of consecutive B-frames; -1 = codec default |
| `threads` | encoder threads; 0 = automatic |
| `width`, `height` | both 0: the size of the first frame and every frame must match. Both set: every frame is scale