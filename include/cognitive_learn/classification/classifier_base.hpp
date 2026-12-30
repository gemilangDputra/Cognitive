#pragma once

/**
 * @file classification/classifier_base.hpp
 * @brief `predict`, `predict_proba` and the input checks every classifier shares.
 */

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <cognitive_learn/common/labels.hpp>

namespace cognitive::learn::classification {
    /**
     * @brief Common surface of the classifiers.
     * @tparam Derived provides `void probabilities(const table<T>&, std::vector<T>&) const`,
     * which fills a zeroed (samples * classes) buffer.
     */
    template<class Derived, class T, device::kind D>
    class classifier_base {
        public:
        /// Class index of each sample, shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            const auto [shares, rows] = evaluate(x, "::predict()");
            std::vector<T> out(rows);
            for (std::size_t i = 0; i < rows; ++i) {
                out[i] = static_cast<T>(detail::best_class(shares.data() + i * classes_, classes_));
            }
            return tensor<T, D>::from_flat({rows}, out);
        }

        /// Probability of each class, shape (samples, classes).
        tensor<T, D> predict_proba(const tensor<T, D>& x) const {
            const auto [shares, rows] = evaluate(x, "::predict_proba()");
            return tensor<T, D>::from_flat({rows, classes_}, shares);
        }

        /// True once `fit` has succeeded.
        bool fitted() const { return classes_ != 0; }
        /// Largest label plus one; zero before `fit`.
        std::size_t class_count() const { return classes_; }

        protected:
        /// @param name class name for error messages, a string literal.
        explicit classifier_base(std::string_view name) : name_(name) {}

        std::string where(std::string_view function) const { return std::string(name_) + std::string(function); }

        /// Call at the end of a successful `fit`.
        void set_fitted(std::size_t features, std::size_t classes) {
            features_ = features;
            classes_ = classes;
        }

        std::size_t features_ = 0;
        std::size_t classes_ = 0;

        private:
        struct evaluation {
            std::vector<T> shares;
            std::size_t rows;
        };

        evaluation evaluate(const tensor<T, D>& x, std::string_view function) const {
            const std::string at = where(function);
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(at);
            const auto data = regression::detail::read_query(x, features_, at);
            std::vector<T> shares(data.rows * classes_, T{0});
            static_cast<const Derived&>(*this).probabilities(data, shares);
            return {std::move(shares), data.rows};
        }

        std::string_view name_;
    };
}
