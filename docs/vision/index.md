# Vision Module

Images, image processing and video on `cognitive::tensor`. Enable with `-DCOGNITIVE_USE_VISION=ON` and link `cognitive::vision`. Requires FFmpeg and stb_image. Namespace: `cognitive::vision`.

`<cognitive_vision/cognitive_vision.hpp>` includes everything. `<cognitive_vision/flat.hpp>` brings the sub-namespaces into `cognitive::vision`.

## Fundamentals

- [Image](image.md)
- [Image files](io.md)
- [Video](video.md)
- [OpenCL images](opencl.md)

## Image processing

- [Color](image_processing/color.md)
- [Geometry](image_processing/geometry.md)
- [Blur](image_processing/blur.md)
- [Filtering](image_processing/filter.md)
- [Edges](image_processing/edge.md)
- [Features](image_processing/feature.md)
- [Segmentation](image_processing/segmentation.md)
- [Morphology](image_processing/morphology.md)
