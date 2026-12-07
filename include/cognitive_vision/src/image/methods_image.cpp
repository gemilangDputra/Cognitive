// Member functions of vision::image that forward to the free functions of image/border.hpp.

#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image/image.hpp>

namespace cognitive::vision {
    image image::pad(std::size_t top, std::size_t bottom, std::size_t left, std::size_t right, border_mode mode,
                     float value) const {
        return cognitive::vision::pad(*this, top, bottom, left, right, mode, value);
    }
    image image::pad(std::size_t amount, border_mode mode, float value) const {
        return cognitive::vision::pad(*this, amount, mode, value);
    }
}
