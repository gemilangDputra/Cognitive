// Standalone check: `<cognitive_vision/image_processing/edge/laplacian_kernel.hpp>` is the only cognitive_vision header included
// here, and it must be enough to use what it offers (the program has to compile and link).
#include <cognitive_vision/image_processing/edge/laplacian_kernel.hpp>

int main() {
    auto k = cognitive::vision::edge::laplacian_kernel::eight_neighbour; (void)k;
    return 0;
}
