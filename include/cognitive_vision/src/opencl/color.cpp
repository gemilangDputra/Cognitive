#include "opencl/kernels.hpp"
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::color {
    namespace {
        void require(const cl_image& img, std::size_t wanted, const char* where) {
            if (img.channels() != wanted) log::raise<log::code::image_channels>(where, img.channels(), where, wanted);
        }

        cl_image three_channels(const cl_image& img, const char* name) {
            cl_image out = cl_image::empty_on(img.context(), img.height(), img.width(), 3);
            detail::kernel(img, name).run(img.height() * img.width(), detail::pixels(img), detail::pixels(out));
            return out;
        }
    }

    cl_image to_grayscale(const cl_image& img) {
        if (img.channels() == 1) return cl_image::from_tensor(img.data());
        if (img.channels() != 3 && img.channels() != 4) {
            log::raise<log::code::image_channels>("to_grayscale()", img.channels(), "to_grayscale", "1, 3 or 4");
        }
        cl_image out = cl_image::empty_on(img.context(), img.height(), img.width(), 1);
        detail::kernel(img, "to_gray").run(out.size(), detail::pixels(img), detail::pixels(out),
                                           static_cast<cl_ulong>(img.channels()));
        return out;
    }

    cl_image gray_to_rgb(const cl_image& img) {
        require(img, 1, "gray_to_rgb()");
        return three_channels(img, "gray_to_rgb");
    }
    cl_image rgb_to_hsv(const cl_image& img) {
        require(img, 3, "rgb_to_hsv()");
        return three_channels(img, "rgb_to_hsv");
    }
    cl_image hsv_to_rgb(const cl_image& img) {
        require(img, 3, "hsv_to_rgb()");
        return three_channels(img, "hsv_to_rgb");
    }

    cl_image invert(const cl_image& img) { return detail::pointwise(img, 0); }
    cl_image adjust_brightness_contrast(const cl_image& img, float contrast, float brightness) {
        return detail::pointwise(img, 1, contrast, brightness);
    }
    cl_image clamp_pixels(const cl_image& img, float low, float high) {
        if (low > high) log::raise<log::code::threshold_range>("clamp_pixels()", low, high);
        return detail::pointwise(img, 2, low, high);
    }
}
#endif
