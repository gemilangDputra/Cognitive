// Standalone check: `<cognitive_vision/image_processing/feature/types.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/feature/types.hpp>

int main() {
    cognitive::vision::feature::corner_params p; cognitive::vision::feature::hough_line l; (void)p; (void)l;
    return 0;
}
