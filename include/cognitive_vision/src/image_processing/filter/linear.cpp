#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/inplace.hpp>
#include "detail/checks.hpp"
#include "image_processing/filter/window.hpp"
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/filter/linear.hpp>

namespace cognitive::vision::filter {
    namespace {
        void require_kernel_1d(const tensor<float>& k) {
            if (k.ndim() != 1) log::raise<log::code::kernel_shape>("filter_separable()", "1-d", shape_text(k.shape()));
            detail::require_odd(k.size(), "filter_separable()");
        }
    }

    image filter_2d(const image& img, const tensor<float>& kernel, border_mode border, float border_value) {
        if (kernel.ndim() != 2) log::raise<log::code::kernel_shape>("filter_2d()", "2-d", shape_text(kernel.shape()));
        const std::size_t kh = kernel.shape()[0], kw = kernel.shape()[1];
        detail::require_odd(kh, "filter_2d()");
        detail::require_odd(kw, "filter_2d()");

        const std::size_t ry = kh / 2, rx = kw / 2, h = img.height(), w = img.width();
        const image padded = pad(img, ry, ry, rx, rx, border, border_value);

        tensor<float> acc = tensor<float>::zeros({h, w, img.channels()});
        for (std::size_t i = 0; i < kh; ++i) {
            for (std::size_t j = 0; j < kw; ++j) {
                const float weight = kernel.at({i, j});
                if (weight == 0.0f) continue;
                acc += detail::window(padded.data(), i, j, h, w) * weight;
            }
        }
        return image::from_tensor(std::move(acc));
    }

    image filter_separable(const image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y,
                           border_mode border, float border_value) {
        require_kernel_1d(kernel_x);
        require_kernel_1d(kernel_y);
        const std::size_t kx = kernel_x.size(), ky = kernel_y.size(), rx = kx / 2, ry = ky / 2;
        const std::size_t h = img.height(), w = img.width(), c = img.channels();
        const image padded = pad(img, ry, ry, rx, rx, border, border_value);

        // Horizontal pass over all (h + 2 ry) rows, then vertical pass.
        tensor<float> rows = tensor<float>::zeros({h + 2 * ry, w, c});
        for (std::size_t j = 0; j < kx; ++j) {
            const float weight = kernel_x.at({j});
            if (weight == 0.0f) continue;
            rows += padded.data().slice(1, j, j + w) * weight;
        }
        tensor<float> acc = tensor<float>::zeros({h, w, c});
        for (std::size_t i = 0; i < ky; ++i) {
            const float weight = kernel_y.at({i});
            if (weight == 0.0f) continue;
            acc += rows.slice(0, i, i + h) * weight;
        }
        return image::from_tensor(std::move(acc));
    }
}
