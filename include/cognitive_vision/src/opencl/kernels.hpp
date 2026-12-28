#pragma once

// Private helpers of the OpenCL sources of cognitive_vision.

#include <cstdlib>
#include <filesystem>
#include <string>

#include <cognitive/log/report.hpp>
#include <cognitive_vision/opencl/image_processing.hpp>

namespace cognitive::vision::detail {
    /// What `set_opencl_kernel_dir` was told.
    std::string& registered_kernel_dir();

    /// vision.cl: from COGNITIVE_VISION_OPENCL_KERNEL_DIR in the environment, else the directory the program
    /// registered (opencl/image.hpp), else the source tree the library was built from.
    inline const std::string& kernel_file() {
        static const std::string file = [] {
            if (const char* env = std::getenv("COGNITIVE_VISION_OPENCL_KERNEL_DIR")) return std::string(env) + "/vision.cl";
            const std::string& registered = registered_kernel_dir();
            if (!registered.empty() && std::filesystem::exists(registered + "/vision.cl")) return registered + "/vision.cl";
            return std::string(COGNITIVE_VISION_OPENCL_SOURCE_DIR) + "/vision.cl";
        }();
        return file;
    }

    /// Extra build options: correctly rounded `/` and `sqrt` (as on the CPU) where the device can do it.
    inline std::string build_options(const device::opencl::context& ctx, const std::string& options) {
        cl_device_fp_config config = 0;
        device::opencl::check(clGetDeviceInfo(ctx.device().id, CL_DEVICE_SINGLE_FP_CONFIG, sizeof config, &config,
                                              nullptr), "clGetDeviceInfo");
        if ((config & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) == 0) return options;
        return options + " -cl-fp32-correctly-rounded-divide-sqrt";
    }

    /// Whether the kernels may use `double`. COGNITIVE_VISION_OPENCL_NO_FP64=1 pretends the device cannot
    /// (to run the fallbacks on a device that can).
    inline bool has_fp64(const device::opencl::context& ctx) {
        const char* off = std::getenv("COGNITIVE_VISION_OPENCL_NO_FP64");
        if (off && std::string(off) == "1") return false;
        return ctx.device().extensions.find("cl_khr_fp64") != std::string::npos;
    }

    inline device::opencl::task& kernel(const std::shared_ptr<device::opencl::context>& ctx, const char* name,
                                        const std::string& options = {}) {
        return device::opencl::cached_task(ctx, kernel_file(), name, build_options(*ctx, options));
    }

    inline device::opencl::task& kernel(const cl_image& img, const char* name, const std::string& options = {}) {
        return kernel(img.context(), name, options);
    }

    inline const device::opencl::buffer<float>& pixels(const cl_image& img) { return img.data().cl_buffer(); }

    inline cl_image like(const cl_image& img) {
        return cl_image::empty_on(img.context(), img.height(), img.width(), img.channels());
    }

    inline cl_long i64(std::size_t v) noexcept { return static_cast<cl_long>(v); }
    inline cl_int mode_of(border_mode m) noexcept { return static_cast<cl_int>(m); }

    /// Local memory tiles pay off where local memory is real: GPUs and accelerators.
    /// COGNITIVE_VISION_OPENCL_TILED=1 / 0 forces them on / off.
    inline bool want_tiles(const device::opencl::context& ctx) {
        if (const char* env = std::getenv("COGNITIVE_VISION_OPENCL_TILED")) {
            if (std::string(env) == "1") return true;
            if (std::string(env) == "0") return false;
        }
        return (ctx.device().type & CL_DEVICE_TYPE_CPU) == 0;
    }

    /// Runs `task` over `planes` planes of height x width in square work-groups, giving it a `__local`
    /// tile of (side + 2 rx) x (side + 2 ry) x `per_pixel` floats as the last argument. False, and
    /// nothing queued, when tiles are not wanted or do not fit the device.
    template<class... Args>
    bool run_tiled(device::opencl::task& task, const device::opencl::context& ctx, std::size_t height,
                   std::size_t width, std::size_t planes, std::size_t rx, std::size_t ry, std::size_t per_pixel,
                   const Args&... args) {
        if (!want_tiles(ctx)) return false;
        const std::size_t limit = task.max_group_size();
        for (std::size_t side = 16; side >= 4; side /= 2) {
            const std::size_t bytes = (side + 2 * rx) * (side + 2 * ry) * per_pixel * sizeof(float);
            if (side * side > limit || bytes > ctx.device().local_memory) continue;
            const auto round_up = [side](std::size_t n) { return (n + side - 1) / side * side; };
            task.run_groups({round_up(width), round_up(height), planes}, {side, side, 1}, args...,
                            device::opencl::local_memory{bytes});
            return true;
        }
        return false;
    }

    inline cl_image pointwise(const cl_image& img, int op, float a = 0.0f, float b = 0.0f) {
        cl_image out = like(img);
        kernel(img, "pointwise").run(img.size(), pixels(img), pixels(out), static_cast<cl_int>(op), a, b);
        return out;
    }

    /// Tells anyone watching the buffer (autograd) that its values are about to change.
    inline void mark_modified(cl_image& img) {
        const_cast<device::opencl::buffer<float>&>(pixels(img)).mark_modified();
    }

    /// `pointwise` from the pixels into the same pixels: no temporary.
    inline cl_image& pointwise_inplace(cl_image& img, int op, float a = 0.0f, float b = 0.0f) {
        mark_modified(img);
        kernel(img, "pointwise").run(img.size(), pixels(img), pixels(img), static_cast<cl_int>(op), a, b);
        return img;
    }

    /// Copies the pixels of `src` into those of `dst` (same shape, same context) and returns `dst`.
    inline cl_image& store(cl_image& dst, const cl_image& src) {
        if (dst.height() != src.height() || dst.width() != src.width() || dst.channels() != src.channels()) {
            log::raise<log::code::image_inplace_shape>("store()", dst.height(), dst.width(), dst.channels(),
                                                       src.height(), src.width(), src.channels());
        }
        if (pixels(dst).handle() == pixels(src).handle()) return dst;
        mark_modified(dst);
        const cl_command_queue queue = dst.context()->queue();
        device::opencl::check(clEnqueueCopyBuffer(queue, pixels(src).handle(), pixels(dst).handle(), 0, 0,
                                                  dst.size() * sizeof(float), 0, nullptr, nullptr),
                              "clEnqueueCopyBuffer");
        device::opencl::check(clFlush(queue), "clFlush");
        return dst;
    }
}
