#include <cognitive_vision/image_processing/geometry/matrix.hpp>
#include <cognitive_vision/image_processing/geometry/translate.hpp>
#include <cognitive_vision/image_processing/geometry/warp.hpp>

namespace cognitive::vision::geometry {
    image translate(const image& img, double dx, double dy, interpolation method, border_mode border,
                    float border_value) {
        const tensor<double> m({{1.0, 0.0, dx}, {0.0, 1.0, dy}});
        return warp_affine(img, m, img.height(), img.width(), method, border, border_value);
    }
}
