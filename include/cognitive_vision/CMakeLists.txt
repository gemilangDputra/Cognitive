# ==============================================================================
# cognitive_vision: images and video. Added by cmake/modules/Vision.cmake when
# -DCOGNITIVE_USE_VISION=ON. It has no include/ of its own: the public headers
# are <cognitive_vision/cognitive_vision.hpp> and <cognitive_vision/*.hpp> in the main include/.
#
# Reads COGNITIVE_VISION_LINK_TARGETS (ffmpeg, stb_image) from Vision.cmake.
# ==============================================================================

include(GNUInstallDirs)

add_library(cognitive_vision
    src/image/border.cpp
    src/image/convert.cpp
    src/image/image.cpp
    src/image/io.cpp
    src/image/methods_color.cpp
    src/image/methods_edge.cpp
    src/image/methods_feature.cpp
    src/image/methods_filter.cpp
    src/image/methods_geometry.cpp
    src/image/methods_image.cpp
    src/image/methods_morphology.cpp
    src/image/methods_segmentation.cpp
    src/image_processing/color/color_space.cpp
    src/image_processing/color/inplace.cpp
    src/image_processing/color/intensity.cpp
    src/image_processing/edge/canny.cpp
    src/image_processing/edge/derivative.cpp
    src/image_processing/edge/inplace.cpp
    src/image_processing/feature/harris.cpp
    src/image_processing/feature/hough.cpp
    src/image_processing/filter/blur.cpp
    src/image_processing/filter/inplace.cpp
    src/image_processing/filter/kernel.cpp
    src/image_processing/filter/linear.cpp
    src/image_processing/geometry/crop.cpp
    src/image_processing/geometry/flip.cpp
    src/image_processing/geometry/inplace.cpp
    src/image_processing/geometry/matrix.cpp
    src/image_processing/geometry/remap.cpp
    src/image_processing/geometry/resize.cpp
    src/image_processing/geometry/rotate.cpp
    src/image_processing/geometry/translate.cpp
    src/image_processing/geometry/warp.cpp
    src/image_processing/morphology/inplace.cpp
    src/image_processing/morphology/morphology.cpp
    src/image_processing/segmentation/color_range.cpp
    src/image_processing/segmentation/inplace.cpp
    src/image_processing/segmentation/kmeans.cpp
    src/image_processing/segmentation/mask.cpp
    src/image_processing/segmentation/threshold.cpp
    src/video/io.cpp
    src/video/video_frame.cpp
    src/video/video_options.cpp
    src/video/video_reader.cpp
    src/video/video_writer.cpp)
add_library(cognitive::vision ALIAS cognitive_vision)

target_link_libraries(cognitive_vision PUBLIC cognitive::cognitive)
# ffmpeg and stb_image are used only inside the .cpp files: consumers do not need their headers.
target_link_libraries(cognitive_vision PRIVATE ${COGNITIVE_VISION_LINK_TARGETS})
# The private helpers are included as "detail/...", "image_processing/...": relative to src/.
target_include_directories(cognitive_vision PRIVATE src)
target_compile_features(cognitive_vision PUBLIC cxx_std_20)

# OpenCL image processing (vision::cl_image). Kernels: opencl/program/vision.cl, read at run time.
if(COGNITIVE_USE_OPENCL)
    target_sources(cognitive_vision PRIVATE
        src/opencl/batch.cpp
        src/opencl/color.cpp
        src/opencl/edge.cpp
        src/opencl/feature.cpp
        src/opencl/hough.cpp
        src/opencl/kmeans.cpp
        src/opencl/filter.cpp
        src/opencl/geometry.cpp
        src/opencl/image.cpp
        src/opencl/inplace.cpp
        src/opencl/methods.cpp
        src/opencl/morphology_segmentation.cpp)
    # Where vision.cl is. The library itself only knows the source tree; programs get the directory that
    # matches how they found the library (in the build: the source tree; installed: under the prefix the
    # package is in now, also after `cmake --install --prefix` or moving it) and hand it to the library
    # (opencl/image.hpp).
    target_compile_definitions(cognitive_vision
        PRIVATE
            "COGNITIVE_VISION_OPENCL_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/opencl/program\""
        INTERFACE
            "COGNITIVE_VISION_OPENCL_KERNEL_DIR=\"$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/opencl/program>$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}/cognitive_vision/opencl/program>\"")
endif()
