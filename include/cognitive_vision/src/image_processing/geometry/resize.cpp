#include <cmath>

#include <cognitive/log/report.hpp>
#include "image_processing/geometry/remap.hpp"
#include <cognitive_vision/image_processing/geometry/resize.hpp>

namespace cognitive::vision::geometry {
    image resize(const image& img, std::size_t height, std::size_t width, interpolation method) {
        if (height == 0 || width == 0) log::raise<log::code::target_size>("resize()", height, width);
        const double sy = static_cast<double>(img.height()) / static_cast<double>(height);
        const double sx = static_cast<double>(img.width()) / static_cast<double>(width);
        // destination pixel centre -> source pixel centre
        detail::inverse_map map{{sx, 0, 0.5 * sx - 0.5, 0, sy, 0.5 * sy - 0.5, 0, 0, 1}, false};
        return detail::remap(img, map, height, width, method, border_mode::replicate, 0.0f);
    }

    image scale(const image& img, double fx, double fy, interpolation method) {
        const double nh = std::round(static_cast<double>(img.height()) * fy);
        const double nw = std::round(static_cast<double>(img.width()) * fx);
        if (!(fx > 0.0) || !(fy > 0.0) || !(nh >= 1.0) || !(nw >= 1.0) || nh > 1e9 || nw > 1e9) {
            log::raise<log::code::scale_invalid>("scale()", fx, fy, nh, nw);
        }
        return resize(img, static_cast<std::size_t>(nh), static_cast<std::size_t>(nw), method);
    }

    image scale(const image& img, double factor, interpolation method) { return scale(img, factor, factor, method); }
}
