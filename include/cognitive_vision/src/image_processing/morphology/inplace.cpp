// In-place forms of the `morphology` operations: compute, then store into the pixels of the image.

#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/morphology/morphology.hpp>

namespace cognitive::vision::morphology {
    image& erode_inplace(image& img, std::size_t ksize, std::size_t iterations) { return detail::store(img, erode(img, ksize, iterations)); }
    image& dilate_inplace(image& img, std::size_t ksize, std::size_t iterations) { return detail::store(img, dilate(img, ksize, iterations)); }
    image& morphology_open_inplace(image& img, std::size_t ksize, std::size_t iterations) { return detail::store(img, morphology_open(img, ksize, iterations)); }
    image& morphology_close_inplace(image& img, std::size_t ksize, std::size_t iterations) { return detail::store(img, morphology_close(img, ksize, iterations)); }
}
