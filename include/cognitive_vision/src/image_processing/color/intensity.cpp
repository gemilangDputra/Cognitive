#include <algorithm>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/clamp.hpp>
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/color/intensity.hpp>

namespace cognitive::vision::color {
    image invert(const image& img) {
        return image::from_tensor(tensor<float>::full({}, 255.0f) - img.data());
    }

    image adjust_brightness_contrast(const image& img, float contrast, float brightness) {
        return image::from_tensor((img.data() * contrast + brightness).clamp(0.0f, 255.0f));
    }

    image clamp_pixels(const image& img, float low, float high) {
        if (low > high) log::raise<log::code::threshold_range>("clamp_pixels()", low, high);
        return image::from_tensor(img.data().clamp(low, high));
    }

    // In place: one pass over the samples, no temporary image.
    image& invert_inplace(image& img) {
        auto access = detail::write_pixels(img);
        float* p = access.data();
        for (std::size_t i = 0; i < img.size(); ++i) p[i] = 255.0f - p[i];
        return img;
    }

    image& adjust_brightness_contrast_inplace(image& img, float contrast, float brightness) {
        auto access = detail::write_pixels(img);
        float* p = access.data();
        for (std::size_t i = 0; i < img.size(); ++i) p[i] = std::clamp(p[i] * contrast + brightness, 0.0f, 255.0f);
        return img;
    }

    image& clamp_pixels_inplace(image& img, float low, float high) {
        if (low > high) log::raise<log::code::threshold_range>("clamp_pixels_inplace()", low, high);
        auto access = detail::write_pixels(img);
        float* p = access.data();
        for (std::size_t i = 0; i < img.size(); ++i) p[i] = std::clamp(p[i], low, high);
        return img;
    }
}
