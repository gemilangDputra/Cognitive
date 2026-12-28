// CPU against OpenCL for the cognitive_vision operations.
//
//   cognitive_vision_benchmark_opencl [--size WxH]... [--repeat N] [--filter TEXT] [--csv]
//
// Every operation runs once to warm up (that compiles its kernels), then N times; the median is printed.
// The device time is the work of the operation alone (the pixels are already on the device and the queue
// is finished); upload and download have rows of their own.
#include <cognitive_vision/cognitive_vision.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace v = cognitive::vision;

namespace {
    v::image picture(std::size_t h, std::size_t w, std::size_t c) {
        std::vector<std::uint8_t> s(h * w * c);
        std::uint32_t state = 7;
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x)
                for (std::size_t k = 0; k < c; ++k) {
                    state = state * 1664525u + 1013904223u;
                    const unsigned block = ((x / 64 + y / 64) % 2) * 150;
                    s[(y * w + x) * c + k] = static_cast<std::uint8_t>(block + (state >> 26) + 20 * k);
                }
        return v::image::from_u8(s, h, w, c);
    }

    double milliseconds(const std::function<void()>& work, int repeat) {
        work();   // warm up
        std::vector<double> times;
        for (int i = 0; i < repeat; ++i) {
            const auto start = std::chrono::steady_clock::now();
            work();
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    }
}

int main(int argc, char** argv) {
    std::vector<std::pair<std::size_t, std::size_t>> sizes;   // width, height
    int repeat = 5;
    std::string filter;
    bool csv = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : nullptr;
        if (arg == "--csv") csv = true;
        else if (arg == "--size" && value) {
            std::size_t w = 0, h = 0;
            if (std::sscanf(value, "%zux%zu", &w, &h) != 2 || w == 0 || h == 0) {
                std::fprintf(stderr, "bad size: %s\n", value);
                return 2;
            }
            sizes.emplace_back(w, h);
            ++i;
        } else if (arg == "--repeat" && value) {
            repeat = std::max(1, std::atoi(value));
            ++i;
        } else if (arg == "--filter" && value) {
            filter = value;
            ++i;
        } else {
            std::fprintf(stderr, "usage: %s [--size WxH]... [--repeat N] [--filter TEXT] [--csv]\n", argv[0]);
            return 2;
        }
    }
    if (sizes.empty()) sizes = {{640, 480}, {1920, 1080}};
    if (cognitive::device::opencl::devices().empty()) {
        std::puts("no OpenCL device");
        return 1;
    }
    const auto ctx = cognitive::device::opencl::default_context();
    const auto& device = ctx->device();
    std::printf("device: %s (%s), %u compute units\n", device.name.c_str(), device.platform_name.c_str(),
                device.compute_units);
    if (csv) std::puts("operation,width,height,cpu_ms,opencl_ms,speedup");

    for (const auto& [w, h] : sizes) {
        const v::image a = picture(h, w, 3), gray = a.to_grayscale(), edges = gray.canny(60, 180);
        const v::cl_image g(a, ctx), ggray(gray, ctx), gedges(edges, ctx);
        const std::vector<float> weights(25, 1.0f / 25.0f);
        const auto k5 = cognitive::tensor<float>::from_flat({5, 5}, std::span<const float>(weights));
        v::feature::hough_line_params lines;
        lines.threshold = static_cast<std::size_t>(std::min(w, h) / 3);

        if (!csv) std::printf("\n%zux%zu\n%-28s %10s %10s %8s\n", w, h, "operation", "cpu ms", "opencl ms", "speedup");
        const auto row = [&](const char* name, const std::function<void()>& cpu, const std::function<void()>& cl) {
            if (!filter.empty() && std::string(name).find(filter) == std::string::npos) return;
            const double host = milliseconds(cpu, repeat);
            const double dev = milliseconds([&] { cl(); ctx->finish(); }, repeat);
            if (csv) std::printf("%s,%zu,%zu,%.3f,%.3f,%.2f\n", name, w, h, host, dev, host / dev);
            else std::printf("%-28s %10.3f %10.3f %7.2fx\n", name, host, dev, host / dev);
            std::fflush(stdout);
        };
        const auto only_device = [&](const char* name, const std::function<void()>& cl) {
            if (!filter.empty() && std::string(name).find(filter) == std::string::npos) return;
            const double dev = milliseconds([&] { cl(); ctx->finish(); }, repeat);
            if (csv) std::printf("%s,%zu,%zu,,%.3f,\n", name, w, h, dev);
            else std::printf("%-28s %10s %10.3f\n", name, "-", dev);
        };
#define BENCH(name, host_call, device_call) row(name, [&] { (void)(host_call); }, [&] { (void)(device_call); })
#define BOTH(name, call) BENCH(name, a.call, g.call)
        only_device("upload", [&] { v::cl_image up(a, ctx); });
        only_device("download", [&] { (void)g.download(); });
        BOTH("to_grayscale", to_grayscale());
        BOTH("rgb_to_hsv", rgb_to_hsv());
        BOTH("invert", invert());
        BOTH("flip_horizontal", flip_horizontal());
        BOTH("rotate", rotate(17.0));
        BOTH("resize_half", resize(h / 2 + 1, w / 2 + 1));
        BOTH("pad", pad(8, v::border_mode::reflect));
        BOTH("filter_2d_5x5", filter_2d(k5));
        BOTH("gaussian_blur_9", gaussian_blur(9, 2.0));
        BOTH("median_blur_3", median_blur(3));
        BOTH("median_blur_5", median_blur(5));
        BOTH("median_blur_7", median_blur(7));
        BOTH("median_blur_9", median_blur(9));
        BOTH("median_blur_15", median_blur(15));
        BOTH("bilateral_filter_9", bilateral_filter(9, 40.0, 4.0));
        BOTH("sobel", sobel());
        BOTH("erode_5", erode(5));
        BENCH("canny", gray.canny(60, 180), ggray.canny(60, 180));
        BENCH("harris_corners", gray.harris_corners(), ggray.harris_corners());
        BENCH("hough_lines", edges.hough_lines(lines), gedges.hough_lines(lines));
        BENCH("hough_circles_10_20", gray.hough_circles(10, 20), ggray.hough_circles(10, 20));
        BENCH("otsu_threshold", gray.otsu_threshold(), ggray.otsu_threshold());
        BENCH("kmeans_4x10", v::segmentation::kmeans_segment(a, 4, 10), v::segmentation::kmeans_segment(g, 4, 10));

        // Video frames (bytes) and batches of 8 pictures.
        const v::video::video_frame frame = v::video::video_frame::from_image(a);
        v::cl_frame_uploader uploader(ctx);
        only_device("frame_upload_bytes", [&] { (void)uploader.upload(frame); });
        only_device("frame_upload_via_image", [&] { v::cl_image up(frame.to_image(), ctx); });
        only_device("frame_download_bytes", [&] { (void)v::download_frame(g); });
        const std::vector<v::image> pictures(8, a);
        const v::cl_image_batch batch(pictures, ctx);
        only_device("batch8_upload", [&] { v::cl_image_batch up(pictures, ctx); });
        only_device("batch8_download", [&] { (void)batch.download(); });
        row("batch8_to_grayscale", [&] { for (const auto& p : pictures) (void)p.to_grayscale(); },
            [&] { (void)batch.to_grayscale(); });
        row("batch8_gaussian_blur_5", [&] { for (const auto& p : pictures) (void)p.gaussian_blur(5, 1.2); },
            [&] { (void)batch.map([](const v::cl_image& p) { return p.gaussian_blur(5, 1.2); }); });
#undef BOTH
#undef BENCH
    }
    return 0;
}
