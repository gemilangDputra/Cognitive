#include <cognitive/log/report.hpp>
#include <cognitive/ops/clamp.hpp>
#include <cognitive_vision/image_processing/segmentation/mask.hpp>

namespace cognitive::vision::segmentation {
    image apply_mask(const image& img, const image& mask) {
        if (!same_size(img, mask)) {
            log::raise<log::code::image_size_mismatch>("apply_mask()", img.height(), img.width(), mask.height(),
                                                       mask.width());
        }
        if (mask.channels() != 1 && mask.channels() != img.channels()) {
            log::raise<log::code::image_channels>("apply_mask()", mask.channels(), "apply_mask", img.channels());
        }
        return image::from_tensor(img.data() * mask.data().clamp(0.0f, 1.0f));
    }
}
