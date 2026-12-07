#pragma once

#include <cstddef>
#include <cstdint>

#include <cognitive/tensor/core.hpp>
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/segmentation/kmeans.hpp
 * @brief Splitting a picture into colour clusters: `kmeans_segment`.
 */

namespace cognitive::vision::segmentation {
    struct kmeans_result {
        image segmented;                  ///< every pixel replaced by the colour of its cluster
        tensor<std::int64_t> labels;      ///< (height, width): the cluster of every pixel
        tensor<float> centers;            ///< (clusters, channels): the cluster colours
    };

    /// Groups the pixels into `clusters` colour clusters (Lloyd's k-means with k-means++ seeding;
    /// the same `seed` gives the same result). Distances between all pixels and all centres are
    /// computed with tensor arithmetic. Works on any channel count.
    kmeans_result kmeans_segment(const image& img, std::size_t clusters, std::size_t iterations = 20,
                                 std::uint32_t seed = 0);
}
