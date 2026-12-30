#pragma once

/**
 * @file common/labels.hpp
 * @brief Class-index targets shared by the classifiers.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::classification::detail {
    inline constexpr std::size_t max_classes = 1'000'000;

    /// Training data with the labels as indices.
    template<class T>
    struct labelled_table {
        regression::detail::table<T> data;
        std::vector<std::size_t> labels;
        std::size_t classes = 0;
    };

    /// Checks `x` and the class indices `y` and copies them to the host.
    template<class T, device::kind D>
    labelled_table<T> read_labelled(const tensor<T, D>& x, const tensor<T, D>& y, std::string_view where) {
        labelled_table<T> out;
        out.data = regression::detail::read_training(x, y, where);
        out.labels.reserve(out.data.rows);
        for (const T value : out.data.y) {
            if (value < T{0} || value != std::floor(value)) {
                log::raise<log::code::class_index_value>(where, value);
            }
            if (value >= static_cast<T>(max_classes)) {
                log::raise<log::code::class_index_range>(where, value, max_classes);
            }
            out.labels.push_back(static_cast<std::size_t>(value));
            out.classes = std::max(out.classes, out.labels.back() + 1);
        }
        return out;
    }

    /// Index of the largest share; ties go to the lower class.
    template<class T>
    std::size_t best_class(const T* proba, std::size_t classes) {
        return static_cast<std::size_t>(std::max_element(proba, proba + classes) - proba);
    }

    /// Turns log-scores into probabilities without overflow.
    inline void softmax(std::vector<double>& scores) {
        const double top = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        for (double& s : scores) sum += (s = std::exp(s - top));
        for (double& s : scores) s /= sum;
    }

    inline double sigmoid(double z) {
        if (z >= 0.0) return 1.0 / (1.0 + std::exp(-z));
        const double e = std::exp(z);
        return e / (1.0 + e);
    }
}
