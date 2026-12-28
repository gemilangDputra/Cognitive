#include <algorithm>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/arg_extrema.hpp>
#include <cognitive/ops/pairwise.hpp>
#include <cognitive/ops/reduce.hpp>
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/segmentation/kmeans.hpp>
#include "image_processing/segmentation/kmeans_steps.hpp"

namespace cognitive::vision::detail {
    std::size_t draw_center(const float* d, std::size_t n, std::mt19937& rng) {
        double total = 0.0;
        for (std::size_t i = 0; i < n; ++i) total += d[i];
        if (total <= 0.0) return std::uniform_int_distribution<std::size_t>(0, n - 1)(rng);
        double target = std::uniform_real_distribution<double>(0.0, total)(rng);
        for (std::size_t i = 0; i < n; ++i) {
            target -= d[i];
            if (target <= 0.0) return i;
        }
        return n - 1;
    }

    void update_centers(const float* p, const std::vector<std::int64_t>& labels, std::size_t k, std::size_t c,
                        std::vector<float>& centers) {
        std::vector<double> sums(k * c, 0.0);
        std::vector<std::size_t> counts(k, 0);
        for (std::size_t i = 0; i < labels.size(); ++i) {
            const auto slot = static_cast<std::size_t>(labels[i]);
            ++counts[slot];
            for (std::size_t j = 0; j < c; ++j) sums[slot * c + j] += p[i * c + j];
        }
        for (std::size_t slot = 0; slot < k; ++slot) {
            if (counts[slot] == 0) continue;
            for (std::size_t j = 0; j < c; ++j)
                centers[slot * c + j] = static_cast<float>(sums[slot * c + j] / static_cast<double>(counts[slot]));
        }
    }
}

namespace cognitive::vision::segmentation {
    // ---- k-means ----------------------------------------------------------------------

    namespace {
        /// Squared distance of every row of `pixels` (n, c) to one `center` (c): (n).
        tensor<float> squared_distance(const tensor<float>& pixels, const tensor<float>& center) {
            const tensor<float> d = pixels - center;
            return (d * d).sum(1);
        }
    }

    kmeans_result kmeans_segment(const image& img, std::size_t clusters, std::size_t iterations, std::uint32_t seed) {
        if (clusters == 0 || iterations == 0) log::raise<log::code::kmeans_clusters>("kmeans_segment()", clusters, iterations);

        const std::size_t n = img.height() * img.width(), c = img.channels();
        std::size_t k = clusters;
        if (k > n) {
            log::warn<log::code::kmeans_few_pixels>("kmeans_segment()", n, clusters, n);
            k = n;
        }
        const tensor<float> pixels = img.data().reshape({detail::as_signed(n), detail::as_signed(c)});
        std::mt19937 rng(seed);

        // ---- k-means++ seeding: each new centre is drawn with probability proportional to the squared
        // distance to the nearest centre chosen so far.
        std::vector<float> centers(k * c);
        const auto put_center = [&](std::size_t slot, std::size_t pixel) {
            for (std::size_t j = 0; j < c; ++j) centers[slot * c + j] = pixels.at({pixel, j});
        };
        const auto center_tensor = [&](std::size_t slot) {
            return tensor<float>::from_flat({c}, std::span<const float>(centers.data() + slot * c, c));
        };
        put_center(0, std::uniform_int_distribution<std::size_t>(0, n - 1)(rng));
        tensor<float> nearest = squared_distance(pixels, center_tensor(0));
        for (std::size_t slot = 1; slot < k; ++slot) {
            std::size_t chosen = 0;
            {
                const auto access = nearest.request_read();
                chosen = detail::draw_center(access.data() + nearest.offset(), n, rng);
            }
            put_center(slot, chosen);
            nearest = nearest.minimum(squared_distance(pixels, center_tensor(slot)));
        }

        // ---- Lloyd iterations. Distances of a block of pixels to all centres are one tensor expression
        // (block, 1, c) - (1, k, c); blocks keep the temporary small for large pictures.
        std::vector<std::int64_t> labels(n, -1);
        const std::size_t block = std::max<std::size_t>(1, (std::size_t{1} << 20) / (k * c));
        const auto assign = [&]() {
            const tensor<float> center_all = tensor<float>::from_flat({k, c}, std::span<const float>(centers)).unsqueeze(0);
            bool changed = false;
            for (std::size_t a = 0; a < n; a += block) {
                const std::size_t b = std::min(n, a + block);
                const tensor<float> diff = pixels.slice(0, a, b).unsqueeze(1) - center_all;   // (m, k, c)
                const tensor<std::int64_t> nearest_center = (diff * diff).sum(2).argmin(1);   // (m)
                const auto access = nearest_center.request_read();
                const std::int64_t* ids = access.data() + nearest_center.offset();
                for (std::size_t i = a; i < b; ++i) {
                    if (labels[i] != ids[i - a]) {
                        labels[i] = ids[i - a];
                        changed = true;
                    }
                }
            }
            return changed;
        };

        bool converged = false;
        for (std::size_t it = 0; it < iterations; ++it) {
            if (!assign()) { converged = true; break; }
            const auto access = pixels.request_read();
            detail::update_centers(access.data() + pixels.offset(), labels, k, c, centers);
        }
        if (!converged) assign();   // labels must match the final centres

        image segmented(img.height(), img.width(), c);
        {
            auto access = detail::write_pixels(segmented);
            float* dst = access.data();
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < c; ++j) dst[i * c + j] = centers[static_cast<std::size_t>(labels[i]) * c + j];
        }
        return kmeans_result{
            std::move(segmented),
            tensor<std::int64_t>::from_flat({img.height(), img.width()}, std::span<const std::int64_t>(labels)),
            tensor<float>::from_flat({k, c}, std::span<const float>(centers))};
    }
}
