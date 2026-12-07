// Member functions of vision::image for the family `color`: each forwards to the free function.
// (Generated shape, written once: see image/image.hpp for what each one does.)

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/color/intensity.hpp>

namespace cognitive::vision {
    image image::to_grayscale() const { return color::to_grayscale(*this); }
    image image::gray_to_rgb() const { return color::gray_to_rgb(*this); }
    image image::rgb_to_hsv() const { return color::rgb_to_hsv(*this); }
    image image::hsv_to_rgb() const { return color::hsv_to_rgb(*this); }
    image image::invert() const { return color::invert(*this); }
    image image::adjust_brightness_contrast(float contrast, float brightness) const { return color::adjust_brightness_contrast(*this, contrast, brightness); }
    image image::clamp_pixels(float low, float high) const { return color::clamp_pixels(*this, low, high); }
    image& image::rgb_to_hsv_inplace() { return color::rgb_to_hsv_inplace(*this); }
    image& image::hsv_to_rgb_inplace() { return color::hsv_to_rgb_inplace(*this); }
    image& image::invert_inplace() { return color::invert_inplace(*this); }
    image& image::adjust_brightness_contrast_inplace(float contrast, float brightness) { return color::adjust_brightness_contrast_inplace(*this, contrast, brightness); }
    image& image::clamp_pixels_inplace(float low, float high) { return color::clamp_pixels_inplace(*this, low, high); }
}
