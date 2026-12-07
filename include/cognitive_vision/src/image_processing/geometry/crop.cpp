#include <cognitive/log/report.hpp>
#include <cognitive_vision/image_processing/geometry/crop.hpp>

namespace cognitive::vision::geometry {
    image crop(const image& img, std::size_t y, std::size_t x, std::size_t height, std::size_t width) {
        const bool fits = height > 0 && width > 0 && y <= img.height() && x <= img.width() &&
                          height <= img.height() - y && width <= img.width() - x;
        if (!fits) log::raise<log::code::image_region>("crop()", y, x, height, width, img.height(), img.width());
        return image::from_tensor(img.data().slice(0, y, y + height).slice(1, x, x + width).copy());
    }
}
