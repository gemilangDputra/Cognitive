#include <algorithm>
#include <array>
#include <vector>

#include <cognitive/kernel/opencl/opencl.hpp>
#include "image_processing/segmentation/otsu.hpp"
#include "opencl/kernels.hpp"
#include <cognitive_vision/image_processing/segmentation/threshold.hpp>
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::morphology {
    namespace {
        cl_image repeat(const cl_image& img, std::size_t ksize, std::size_t iterations, bool dilating,
                        const char* where) {
            if (ksize == 0 || ksize % 2 == 0) log::raise<log::code::kernel_size>(where, ksize);
            cl_image current = cl_image::from_tensor(img.data());
            for (std::size_t i = 0; i < iterations; ++i) {
                for (const cl_int vertical : {0, 1}) {
                    cl_image next = detail::like(current);
                    detail::kernel(current, "morph").run(
                        current.size(), detail::pixels(current), detail::pixels(next), detail::i64(img.height()),
                        detail::i64(img.width()), detail::i64(img.channels()), detail::i64(ksize), vertical,
                        static_cast<cl_int>(dilating));
                    current = next;
                }
            }
            return current;
        }
    }

    cl_image erode(const cl_image& img, std::size_t ksize, std::size_t iterations) {
        return repeat(img, ksize, iterations, false, "erode()");
    }
    cl_image dilate(const cl_image& img, std::size_t ksize, std::size_t iterations) {
        return repeat(img, ksize, iterations, true, "dilate()");
    }
    cl_image morphology_open(const cl_image& img, std::size_t ksize, std::size_t iterations) {
        return dilate(erode(img, ksize, iterations), ksize, iterations);
    }
    cl_image morphology_close(const cl_image& img, std::size_t ksize, std::size_t iterations) {
        return erode(dilate(img, ksize, iterations), ksize, iterations);
    }
}

namespace cognitive::vision::segmentation {
    cl_image threshold(const cl_image& img, double thresh, double max_value, threshold_type type) {
        // The order of threshold_type: binary, binary_inv, trunc, to_zero, to_zero_inv.
        return detail::pointwise(img, 3 + static_cast<int>(type), static_cast<float>(thresh),
                                 static_cast<float>(max_value));
    }

    double otsu_threshold(const cl_image& gray) {
        if (gray.channels() != 1) {
            log::raise<log::code::image_channels>("otsu_threshold()", gray.channels(), "otsu_threshold()", 1);
        }
        device::opencl::buffer<cl_uint> bins(gray.context(), 256);
        bins.fill(0, 256, 0u);
        const std::size_t width = cognitive::detail::cl::reduction_width(*gray.context());
        detail::kernel(gray, "histogram").run(std::min(width, gray.size()), detail::pixels(gray), bins,
                                              static_cast<cl_ulong>(gray.size()));
        const std::vector<cl_uint> counts = bins.read();
        std::array<double, 256> histogram{};
        std::copy(counts.begin(), counts.end(), histogram.begin());
        return detail::otsu_from_histogram(histogram, gray.size());
    }

    cl_image in_range(const cl_image& img, const std::vector<float>& lower, const std::vector<float>& upper) {
        if (lower.size() != img.channels() || upper.size() != img.channels()) {
            log::raise<log::code::range_channels>("in_range()", lower.size(), upper.size(), img.channels());
        }
        for (std::size_t k = 0; k < lower.size(); ++k) {
            if (lower[k] > upper[k]) log::raise<log::code::threshold_range>("in_range()", lower[k], upper[k]);
        }
        cl_image out = cl_image::empty_on(img.context(), img.height(), img.width(), 1);
        detail::kernel(img, "in_range").run(
            out.size(), detail::pixels(img), detail::pixels(out),
            device::opencl::buffer<float>(img.context(), lower), device::opencl::buffer<float>(img.context(), upper),
            detail::i64(img.channels()));
        return out;
    }

    cl_image segment_hsv(const cl_image& rgb, const hsv_range& range) {
        const cl_image hsv = color::rgb_to_hsv(rgb);
        cl_image out = cl_image::empty_on(rgb.context(), rgb.height(), rgb.width(), 1);
        detail::kernel(rgb, "hsv_select").run(
            out.size(), detail::pixels(hsv), detail::pixels(out), range.hue_min, range.hue_max,
            range.saturation_min, range.saturation_max, range.value_min, range.value_max);
        return out;
    }

    cl_image apply_mask(const cl_image& img, const cl_image& mask) {
        if (img.height() != mask.height() || img.width() != mask.width()) {
            log::raise<log::code::image_size_mismatch>("apply_mask()", img.height(), img.width(), mask.height(),
                                                       mask.width());
        }
        if (mask.channels() != 1 && mask.channels() != img.channels()) {
            log::raise<log::code::image_channels>("apply_mask()", mask.channels(), "apply_mask", img.channels());
        }
        if (img.context() != mask.context()) log::raise<log::code::device_mismatch>("apply_mask()");
        cl_image out = detail::like(img);
        detail::kernel(img, "apply_mask").run(img.size(), detail::pixels(img), detail::pixels(mask),
                                              detail::pixels(out), detail::i64(img.channels()),
                                              detail::i64(mask.channels()));
        return out;
    }
}
#endif
