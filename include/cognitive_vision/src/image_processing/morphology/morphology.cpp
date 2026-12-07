#include <string_view>

#include <cognitive/ops/pairwise.hpp>
#include "detail/checks.hpp"
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/morphology/morphology.hpp>

namespace cognitive::vision::morphology {
    namespace {
        enum class kind { erode, dilate };

        tensor<float> combine(const tensor<float>& a, const tensor<float>& b, kind k) {
            return k == kind::erode ? a.minimum(b) : a.maximum(b);
        }

        /// One pass: the window minimum / maximum is separable, so it is a horizontal then a vertical sweep of
        /// shifted views combined with `minimum` / `maximum`.
        image pass(const image& img, std::size_t ksize, kind k) {
            const std::size_t r = ksize / 2, h = img.height(), w = img.width();
            const image padded = pad(img, r, border_mode::replicate);

            tensor<float> rows = padded.data().slice(1, 0, w);   // (h + 2r, w, c)
            for (std::size_t j = 1; j < ksize; ++j) rows = combine(rows, padded.data().slice(1, j, j + w), k);
            tensor<float> out = rows.slice(0, 0, h);
            for (std::size_t i = 1; i < ksize; ++i) out = combine(out, rows.slice(0, i, i + h), k);
            return image::from_tensor(std::move(out));
        }

        image repeat(const image& img, std::size_t ksize, std::size_t iterations, kind k, std::string_view where) {
            detail::require_odd(ksize, where);
            image current = img.clone();
            for (std::size_t i = 0; i < iterations; ++i) current = pass(current, ksize, k);
            return current;
        }
    }

    image erode(const image& img, std::size_t ksize, std::size_t iterations) {
        return repeat(img, ksize, iterations, kind::erode, "erode()");
    }

    image dilate(const image& img, std::size_t ksize, std::size_t iterations) {
        return repeat(img, ksize, iterations, kind::dilate, "dilate()");
    }

    image morphology_open(const image& img, std::size_t ksize, std::size_t iterations) {
        return dilate(erode(img, ksize, iterations), ksize, iterations);
    }

    image morphology_close(const image& img, std::size_t ksize, std::size_t iterations) {
        return erode(dilate(img, ksize, iterations), ksize, iterations);
    }
}
