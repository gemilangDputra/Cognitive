// k-means: distances and labels on the device, the random draws and the centre means on the host with the
// CPU code, so a seed gives the same clusters on both. Needs cl_khr_fp64; without it the CPU function runs.

#include <algorithm>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "detail/pixels.hpp"
#include "image_processing/segmentation/kmeans_steps.hpp"
#include "opencl/kernels.hpp"
#include <cognitive_vision/image_processing/segmentation/kmeans.hpp>
#if COGNITIVE_HAS_OPENCL

namespace cognitive::vision::segmentation {
    cl_kmeans_result kmeans_segment(const cl_image& img, std::size_t clusters, std::size_t iterations,
                                    std::uint32_t seed) {
        if (clusters == 0 || iterations == 0) log::raise<log::code::kmeans_clusters>("kmeans_segment()", clusters, iterations);
        if (!detail::has_fp64(*img.context())) {
            kmeans_result host = kmeans_segment(img.download(), clusters, iterations, seed);
            return {cl_image(host.segmented, img.context()), std::move(host.labels), std::move(host.centers)};
        }

        const std::size_t n = img.height() * img.width(), c = img.channels();
        std::size_t k = clusters;
        if (k > n) {
            log::warn<log::code::kmeans_few_pixels>("kmeans_segment()", n, clusters, n);
            k = n;
        }
        const auto& ctx = img.context();
        const image host_image = img.download();
        const auto access = detail::read_pixels(host_image);
        const float* pixels = access.data();
        std::mt19937 rng(seed);

        std::vector<float> centers(k * c);
        const auto put_center = [&](std::size_t slot, std::size_t pixel) {
            std::copy_n(pixels + pixel * c, c, centers.data() + slot * c);
        };
        device::opencl::buffer<float> device_centers(ctx, k * c);
        device::opencl::buffer<float> nearest(ctx, n);
        put_center(0, std::uniform_int_distribution<std::size_t>(0, n - 1)(rng));
        for (std::size_t slot = 1; slot < k; ++slot) {
            device_centers.write(centers);
            detail::kernel(img, "kmeans_seed", "-DCOGNITIVE_FP64").run(
                n, detail::pixels(img), device_centers, nearest, detail::i64(c), detail::i64(slot - 1));
            const std::vector<float> distance = nearest.read();
            put_center(slot, detail::draw_center(distance.data(), n, rng));
        }

        std::vector<std::int64_t> labels(n, -1);
        device::opencl::buffer<cl_int> device_labels(ctx, n);
        const auto assign = [&] {
            device_centers.write(centers);
            detail::kernel(img, "kmeans_assign", "-DCOGNITIVE_FP64").run(
                n, detail::pixels(img), device_centers, device_labels, detail::i64(c), detail::i64(k));
            const std::vector<cl_int> ids = device_labels.read();
            bool changed = false;
            for (std::size_t i = 0; i < n; ++i) {
                if (labels[i] != ids[i]) {
                    labels[i] = ids[i];
                    changed = true;
                }
            }
            return changed;
        };

        bool converged = false;
        for (std::size_t it = 0; it < iterations; ++it) {
            if (!assign()) { converged = true; break; }
            detail::update_centers(pixels, labels, k, c, centers);
        }
        if (!converged) assign();

        device_centers.write(centers);
        cl_image segmented = detail::like(img);
        detail::kernel(img, "kmeans_paint").run(img.size(), device_labels, device_centers, detail::pixels(segmented),
                                                detail::i64(c));
        return {std::move(segmented),
                tensor<std::int64_t>::from_flat({img.height(), img.width()}, std::span<const std::int64_t>(labels)),
                tensor<float>::from_flat({k, c}, std::span<const float>(centers))};
    }
}
#endif
