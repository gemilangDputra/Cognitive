// Member functions of vision::image for the family `morphology`: each forwards to the free function.
// (Generated shape, written once: see image/image.hpp for what each one does.)

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/morphology/morphology.hpp>

namespace cognitive::vision {
    image image::erode(std::size_t ksize, std::size_t iterations) const { return morphology::erode(*this, ksize, iterations); }
    image image::dilate(std::size_t ksize, std::size_t iterations) const { return morphology::dilate(*this, ksize, iterations); }
    image image::morphology_open(std::size_t ksize, std::size_t iterations) const { return morphology::morphology_open(*this, ksize, iterations); }
    image image::morphology_close(std::size_t ksize, std::size_t iterations) const { return morphology::morphology_close(*this, ksize, iterations); }
    image& image::erode_inplace(std::size_t ksize, std::size_t iterations) { return morphology::erode_inplace(*this, ksize, iterations); }
    image& image::dilate_inplace(std::size_t ksize, std::size_t iterations) { return morphology::dilate_inplace(*this, ksize, iterations); }
    image& image::morphology_open_inplace(std::size_t ksize, std::size_t iterations) { return morphology::morphology_open_inplace(*this, ksize, iterations); }
    image& image::morphology_close_inplace(std::size_t ksize, std::size_t iterations) { return morphology::morphology_close_inplace(*this, ksize, iterations); }
}
