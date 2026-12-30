# OpenCL Images

Requires `-DCOGNITIVE_USE_OPENCL=ON`. Headers: `<cognitive_vision/opencl/*.hpp>`.

`vision::cl_image` holds a picture in device memory with the same layout and scale as `image`. No autograd.

```cpp
#include <cognitive_vision/opencl/image.hpp>
#include <cognitive_vision/opencl/image_processing.hpp>
namespace vision = cognitive::vision;

vision::image img(64, 64, 3);
vision::cl_image gpu(img);                                   // upload
auto soft = vision::filter::gaussian_blur(gpu, 5, 1.2);
auto edges = vision::edge::sobel(soft);
vision::image out = edges.download();
```

`cl_image` mirrors the `image` member operations for color, geometry, filtering, derivatives, Canny, corner and Hough detection, thresholds, masks, k-means and morphology.

## Batches and video

| Type or function | Purpose |
|---|---|
| `cl_image_batch` | Many same-sized pictures; `at`, `set`, `map`, `download` |
| `cl_frame_uploader` | Reusable video frame upload (not thread safe) |
| `upload_frame`, `download_frame` | Single-frame transfer |
