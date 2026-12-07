// Standalone check: `<cognitive_vision/image_processing/segmentation/hsv_range.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/segmentation/hsv_range.hpp>

int main() {
    cognitive::vision::segmentation::hsv_range r{.hue_min = 340, .hue_max = 20}; (void)r;
    return 0;
}
