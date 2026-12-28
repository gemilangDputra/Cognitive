#pragma once

/**
 * @file cognitive_vision.hpp
 * @brief Convenience header of the cognitive_vision module: includes every part of it.
 *
 *     cmake -B build -DCOGNITIVE_USE_VISION=ON
 *     target_link_libraries(my_app PRIVATE cognitive::vision)
 *
 * Nothing in the module needs this header: every header below includes exactly what it uses and
 * can be included on its own (`#include <cognitive_vision/image_processing/filter/blur.hpp>` is
 * enough to blur). Include this one only to get everything at once.
 *
 * Everything lives under `cognitive::vision`. Pictures are `vision::image` (a float tensor,
 * height x width x channels, 0..255), video pictures are `vision::video::video_frame`, and all image
 * mathematics runs on `cognitive::tensor`. The operations are grouped by namespace:
 *
 *   vision::                   image, border_mode, pad, load_image / save_image, to_tensor / from_tensor
 *   vision::color::            to_grayscale, rgb_to_hsv, invert, adjust_brightness_contrast, ...
 *   vision::geometry::         resize, rotate, translate, flip, crop, warp_affine, warp_perspective, matrices
 *   vision::filter::           filter_2d, box_blur, gaussian_blur, median_blur, bilateral_filter
 *   vision::edge::             sobel, scharr, laplacian, laplacian_of_gaussian, gradient_*, canny
 *   vision::feature::          harris / shi_tomasi corners, hough_lines, hough_segments, hough_circles
 *   vision::segmentation::     threshold, in_range, segment_hsv, apply_mask, kmeans_segment
 *   vision::morphology::       erode, dilate, morphology_open, morphology_close
 *   vision::video::            pixel_format, video_frame, video_reader, video_writer, load_video / save_video (FFmpeg)
 *
 * Every operation is also a member of `vision::image` (`img.gaussian_blur(5)`), and where the result has
 * the size of the input there is an in-place form (`img.gaussian_blur_inplace(5)`).
 * `<cognitive_vision/flat.hpp>` brings every namespace into `cognitive::vision` for code that wants the
 * old flat names (`vision::resize`, `vision::canny`, ...).
 *
 *   image/                     the picture itself
 *     image.hpp                  the image type (and its member functions)
 *     border_mode.hpp, border.hpp  border_mode, pad
 *     layout.hpp, convert.hpp    HWC / CHW, tensor_options, to_tensor, from_tensor, to_batch
 *     io.hpp                     load_image, save_image
 *
 *   image_processing/          operations on pictures, one folder (and namespace) per family
 *     color/  geometry/  filter/  edge/  feature/  segmentation/  morphology/
 *
 *   opencl/                    vision::cl_image and the operations on it (needs COGNITIVE_USE_OPENCL)
 *
 *   video/                     moving pictures
 *     pixel_format.hpp, video_frame.hpp, video_reader.hpp
 *     video_options.hpp, video_writer.hpp, load_options.hpp, io.hpp  (encoding, load_video, save_video)
 */

#include <cognitive_vision/module.hpp>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/border_mode.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image/layout.hpp>
#include <cognitive_vision/image/convert.hpp>
#include <cognitive_vision/image/io.hpp>

#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/color/intensity.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>
#include <cognitive_vision/image_processing/geometry/matrix.hpp>
#include <cognitive_vision/image_processing/geometry/warp.hpp>
#include <cognitive_vision/image_processing/geometry/resize.hpp>
#include <cognitive_vision/image_processing/geometry/rotate.hpp>
#include <cognitive_vision/image_processing/geometry/translate.hpp>
#include <cognitive_vision/image_processing/geometry/flip.hpp>
#include <cognitive_vision/image_processing/geometry/crop.hpp>
#include <cognitive_vision/image_processing/filter/kernel.hpp>
#include <cognitive_vision/image_processing/filter/linear.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/edge/laplacian_kernel.hpp>
#include <cognitive_vision/image_processing/edge/derivative.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image_processing/feature/types.hpp>
#include <cognitive_vision/image_processing/feature/harris.hpp>
#include <cognitive_vision/image_processing/feature/hough.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold_type.hpp>
#include <cognitive_vision/image_processing/segmentation/hsv_range.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold.hpp>
#include <cognitive_vision/image_processing/segmentation/color_range.hpp>
#include <cognitive_vision/image_processing/segmentation/mask.hpp>
#include <cognitive_vision/image_processing/segmentation/kmeans.hpp>
#include <cognitive_vision/image_processing/morphology/morphology.hpp>

// Empty without OpenCL.
#include <cognitive_vision/opencl/image.hpp>
#include <cognitive_vision/opencl/image_processing.hpp>
#include <cognitive_vision/opencl/batch.hpp>

#include <cognitive_vision/video/pixel_format.hpp>
#include <cognitive_vision/video/video_frame.hpp>
#include <cognitive_vision/video/video_reader.hpp>
#include <cognitive_vision/video/video_options.hpp>
#include <cognitive_vision/video/video_writer.hpp>
#include <cognitive_vision/video/load_options.hpp>
#include <cognitive_vision/video/io.hpp>
