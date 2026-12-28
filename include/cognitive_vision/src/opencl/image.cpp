#include <cognitive/geometry/text.hpp>
#include "opencl/kernels.hpp"
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::detail {
    std::string& registered_kernel_dir() {
        static std::string directory;   // constructed on first use: registration runs during static init
        return directory;
    }

    bool set_opencl_kernel_dir(const char* directory) {
        registered_kernel_dir() = directory;
        return true;
    }
}

namespace cognitive::vision {
    namespace {
        cl_image::tensor_type upload(const image& img, const cl_image::context_type& ctx) {
            const auto access = img.data().request_read();
            const float* first = access.data() + img.data().offset();
            return cl_image::tensor_type::from_flat_on(ctx, img.data().shape(),
                                                       std::vector<float>(first, first + img.size()));
        }
    }

    cl_image::cl_image(const image& img) : cl_image(img, device::opencl::default_context()) {}
    cl_image::cl_image(const image& img, const context_type& ctx) : pixels_(upload(img, ctx)) {}

    cl_image cl_image::from_tensor(const tensor_type& pixels) {
        if (pixels.ndim() != 3) {
            log::raise<log::code::image_tensor_shape>("cl_image::from_tensor()", shape_text(pixels.shape()));
        }
        if (pixels.size() == 0) log::raise<log::code::image_empty>("cl_image::from_tensor()");
        return cl_image(pixels.detach().packed());
    }

    cl_image cl_image::empty_on(const context_type& ctx, std::size_t height, std::size_t width, std::size_t channels) {
        if (height == 0 || width == 0 || channels == 0) log::raise<log::code::image_empty>("cl_image::empty_on()");
        return cl_image(tensor_type::empty_on(ctx, {height, width, channels}));
    }

    image cl_image::download() const {
        return image::from_tensor(pixels_.to<device::kind::cpu>());
    }

    cl_image pad(const cl_image& img, std::size_t top, std::size_t bottom, std::size_t left, std::size_t right,
                 border_mode mode, float value) {
        cl_image out = cl_image::empty_on(img.context(), img.height() + top + bottom, img.width() + left + right,
                                          img.channels());
        detail::kernel(img, "pad_border").run(
            out.size(), detail::pixels(img), detail::pixels(out), detail::i64(img.height()), detail::i64(img.width()),
            detail::i64(img.channels()), detail::i64(out.width()), detail::i64(top), detail::i64(left),
            detail::mode_of(mode), value);
        return out;
    }

    cl_image pad(const cl_image& img, std::size_t amount, border_mode mode, float value) {
        return pad(img, amount, amount, amount, amount, mode, value);
    }
}
#endif
