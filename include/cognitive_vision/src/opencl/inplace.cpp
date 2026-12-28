// In-place forms of the device operations. Per-sample ones write straight into the pixels; the others
// compute into a temporary and copy it back, so every copy of the handle sees the result.

#include "opencl/kernels.hpp"
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::color {
    cl_image& invert_inplace(cl_image& img) { return detail::pointwise_inplace(img, 0); }
    cl_image& adjust_brightness_contrast_inplace(cl_image& img, float contrast, float brightness) {
        return detail::pointwise_inplace(img, 1, contrast, brightness);
    }
    cl_image& clamp_pixels_inplace(cl_image& img, float low, float high) {
        if (low > high) log::raise<log::code::threshold_range>("clamp_pixels_inplace()", low, high);
        return detail::pointwise_inplace(img, 2, low, high);
    }
    cl_image& rgb_to_hsv_inplace(cl_image& img) { return detail::store(img, rgb_to_hsv(img)); }
    cl_image& hsv_to_rgb_inplace(cl_image& img) { return detail::store(img, hsv_to_rgb(img)); }
}

namespace cognitive::vision::segmentation {
    cl_image& threshold_inplace(cl_image& img, double thresh, double max_value, threshold_type type) {
        return detail::pointwise_inplace(img, 3 + static_cast<int>(type), static_cast<float>(thresh),
                                         static_cast<float>(max_value));
    }
    cl_image& apply_mask_inplace(cl_image& img, const cl_image& mask) { return detail::store(img, apply_mask(img, mask)); }
}

namespace cognitive::vision::geometry {
    cl_image& flip_horizontal_inplace(cl_image& img) {
        return detail::store(img, flip_horizontal(img));
    }
    cl_image& flip_vertical_inplace(cl_image& img) {
        return detail::store(img, flip_vertical(img));
    }
    cl_image& rotate_inplace(cl_image& img, double degrees, interpolation method, border_mode border, float border_value) {
        return detail::store(img, rotate(img, degrees, false, method, border, border_value));
    }
    cl_image& translate_inplace(cl_image& img, double dx, double dy, interpolation method, border_mode border, float border_value) {
        return detail::store(img, translate(img, dx, dy, method, border, border_value));
    }
}

namespace cognitive::vision::filter {
    cl_image& box_blur_inplace(cl_image& img, std::size_t ksize, border_mode border) {
        return detail::store(img, box_blur(img, ksize, border));
    }
    cl_image& gaussian_blur_inplace(cl_image& img, std::size_t ksize, double sigma, border_mode border) {
        return detail::store(img, gaussian_blur(img, ksize, sigma, border));
    }
    cl_image& median_blur_inplace(cl_image& img, std::size_t ksize) {
        return detail::store(img, median_blur(img, ksize));
    }
    cl_image& bilateral_filter_inplace(cl_image& img, std::size_t diameter, double sigma_color, double sigma_space, border_mode border) {
        return detail::store(img, bilateral_filter(img, diameter, sigma_color, sigma_space, border));
    }
    cl_image& filter_2d_inplace(cl_image& img, const tensor<float>& kernel, border_mode border, float border_value) {
        return detail::store(img, filter_2d(img, kernel, border, border_value));
    }
    cl_image& filter_separable_inplace(cl_image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border, float border_value) {
        return detail::store(img, filter_separable(img, kernel_x, kernel_y, border, border_value));
    }
}

namespace cognitive::vision::edge {
    cl_image& sobel_x_inplace(cl_image& img, border_mode border) {
        return detail::store(img, sobel_x(img, border));
    }
    cl_image& sobel_y_inplace(cl_image& img, border_mode border) {
        return detail::store(img, sobel_y(img, border));
    }
    cl_image& scharr_x_inplace(cl_image& img, border_mode border) {
        return detail::store(img, scharr_x(img, border));
    }
    cl_image& scharr_y_inplace(cl_image& img, border_mode border) {
        return detail::store(img, scharr_y(img, border));
    }
    cl_image& sobel_inplace(cl_image& img, border_mode border) {
        return detail::store(img, sobel(img, border));
    }
    cl_image& scharr_inplace(cl_image& img, border_mode border) {
        return detail::store(img, scharr(img, border));
    }
    cl_image& laplacian_inplace(cl_image& img, border_mode border) {
        return detail::store(img, laplacian(img, border));
    }
    cl_image& laplacian_inplace(cl_image& img, laplacian_kernel kind, border_mode border) {
        return detail::store(img, laplacian(img, kind, border));
    }
    cl_image& laplacian_of_gaussian_inplace(cl_image& img, std::size_t ksize, double sigma, border_mode border) {
        return detail::store(img, laplacian_of_gaussian(img, ksize, sigma, border));
    }
}

namespace cognitive::vision::morphology {
    cl_image& erode_inplace(cl_image& img, std::size_t ksize, std::size_t iterations) {
        return detail::store(img, erode(img, ksize, iterations));
    }
    cl_image& dilate_inplace(cl_image& img, std::size_t ksize, std::size_t iterations) {
        return detail::store(img, dilate(img, ksize, iterations));
    }
    cl_image& morphology_open_inplace(cl_image& img, std::size_t ksize, std::size_t iterations) {
        return detail::store(img, morphology_open(img, ksize, iterations));
    }
    cl_image& morphology_close_inplace(cl_image& img, std::size_t ksize, std::size_t iterations) {
        return detail::store(img, morphology_close(img, ksize, iterations));
    }
}
#endif
