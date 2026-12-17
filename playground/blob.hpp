#pragma once

#include <cognitive_learn/nn/trainer.hpp>

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

// Gaussian blobs for 5 classes, one centre per class on a circle of radius 3.
// Colmns are samples: input {2, 1}, one-hot target {5, 1}.
inline std::vector<cognitive::learn::nn::sample<float>> make_blobs(std::size_t per_class, float std_dev, unsigned seed) {
    constexpr int classes = 5;
    constexpr float radius = 3.0f;
    constexpr float pi = 3.14159265f;

    std::mt19937 rng{seed};
    std::normal_distribution<float> noise(0.0f, std_dev);

    std::vector<cognitive::learn::nn::sample<float>> data;
    data.reserve(per_class * classes);
    for (int c = 0; c < classes; ++c) {
        const float cx = radius * std::cos(2 * pi * c / classes);
        const float cy = radius * std::sin(2 * pi * c / classes);
        for (std::size_t i = 0; i < per_class; ++i) {
            const std::vector<float> xv{cx + noise(rng), cy + noise(rng)};
            std::vector<float> onehot(classes, 0.0f);
            onehot[c] = 1.0f;
            cognitive::tensor<float> x = cognitive::tensor<float>::from_flat(cognitive::shape_t{2, 1}, xv);
            cognitive::tensor<float> y = cognitive::tensor<float>::from_flat(cognitive::shape_t{classes, 1}, onehot);
            data.push_back({x, y});
        }
    }
    return data;
}