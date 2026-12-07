// Standalone check: `<cognitive_vision/image_processing/segmentation/threshold_type.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/segmentation/threshold_type.hpp>

int main() {
    auto t = cognitive::vision::segmentation::threshold_type::trunc; (void)t;
    return 0;
}
