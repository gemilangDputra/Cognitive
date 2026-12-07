// Member functions of vision::image for the family `geometry`: each forwards to the free function.
// (Generated shape, written once: see image/image.hpp for what each one does.)

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/geometry/warp.hpp>
#include <cognitive_vision/image_processing/geometry/resize.hpp>
#include <cognitive_vision/image_processing/geometry/rotate.hpp>
#include <cognitive_vision/image_processing/geometry/translate.hpp>
#include <cognitive_vision/image_processing/geometry/flip.hpp>
#include <cognitive_vision/image_processing/geometry/crop.hpp>

namespace cognitive::vision {
    image image::resize(std::size_t height, std::size_t width, geometry::interpolation method) const { return geometry::resize(*this, height, width, method); }
    image image::scale(double fx, double fy, geometry::interpolation method) const { return geometry::scale(*this, fx, fy, method); }
    image image::scale(double factor, geometry::interpolation method) const { return geometry::scale(*this, factor, method); }
    image image::rotate(double degrees, bool expand, geometry::interpolation method, border_mode border, float border_value) const { return geometry::rotate(*this, degrees, expand, method, border, border_value); }
    image image::rotate90(int quarter_turns) const { return geometry::rotate90(*this, quarter_turns); }
    image image::translate(double dx, double dy, geometry::interpolation method, border_mode border, float border_value) const { return geometry::translate(*this, dx, dy, method, border, border_value); }
    image image::flip_horizontal() const { return geometry::flip_horizontal(*this); }
    image image::flip_vertical() const { return geometry::flip_vertical(*this); }
    image image::crop(std::size_t y, std::size_t x, std::size_t height, std::size_t width) const { return geometry::crop(*this, y, x, height, width); }
    image image::warp_affine(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method, border_mode border, float border_value) const { return geometry::warp_affine(*this, matrix, out_height, out_width, method, border, border_value); }
    image image::warp_perspective(const tensor<double>& matrix, std::size_t out_height, std::size_t out_width, geometry::interpolation method, border_mode border, float border_value) const { return geometry::warp_perspective(*this, matrix, out_height, out_width, method, border, border_value); }
    image& image::rotate_inplace(double degrees, geometry::interpolation method, border_mode border, float border_value) { return geometry::rotate_inplace(*this, degrees, method, border, border_value); }
    image& image::translate_inplace(double dx, double dy, geometry::interpolation method, border_mode border, float border_value) { return geometry::translate_inplace(*this, dx, dy, method, border, border_value); }
    image& image::flip_horizontal_inplace() { return geometry::flip_horizontal_inplace(*this); }
    image& image::flip_vertical_inplace() { return geometry::flip_vertical_inplace(*this); }
}
