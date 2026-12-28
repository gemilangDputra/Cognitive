#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <cognitive/kernel/native/linalg_batch.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/ops/linalg_results.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/properties/is_can_math.hpp>

/**
 * @file lstsq.hpp
 * @brief Implementation behind cognitive/ops/lstsq.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    template<backend::selector B, typename T, device::kind D>
    lstsq_result<T, D> lstsq_impl(const tensor<T, D>& a, const tensor<T, D>& b, const std::optional<T>& rcond,
                                  std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n);
        const bool vector = b.ndim() == 1 && a.ndim() == 2;
        const auto misfit = [&] { log::raise<log::code::linalg_rhs_shape>(where, shape_text(b.shape()), shape_text(a.shape())); };
        if (vector) {
            if (b.shape()[0] != m) misfit();
        } else {
            if (b.ndim() < 2) misfit();
            const matrix_batch bm = matrix_batch_of(b.shape(), where);
            if (bm.rows != m || bm.batch != am.batch) misfit();
        }
        const tensor<T, D> rhs = vector ? b.detach().unsqueeze(1) : b.detach();
        const std::size_t r = rhs.shape().back();
        require_finite_tensor(where, rhs, am.count, true);

        const svd_result<T, D> f = svd_impl<B>(a.detach(), where);     // also checks that a is finite
        const backend::kind used = backend::last_used();

        tensor<std::int64_t> ranks = tensor<std::int64_t>::zeros(am.batch);
        tensor<T> inverse = tensor<T>::zeros(batched(am.batch, {k, std::size_t{1}}));   // 1 / s, 0 if negligible
        bool deficient = false;
        if (k > 0 && am.count > 0) {
            const tensor<T> s = packed(f.s.template to<device::kind::cpu>());
            const auto in = s.request_read();
            auto wr = ranks.request_write();
            auto wi = inverse.request_write();
            const T factor = rcond ? *rcond : static_cast<T>(static_cast<T>(std::max(m, n)) * properties::epsilon<T>());
            for (std::size_t i = 0; i < am.count; ++i) {
                const std::int64_t count = invert_singular_values(in.data() + s.offset() + i * k, k, factor,
                                                                  wi.data() + i * k);
                wr.data()[i] = count;
                deficient = deficient || count != static_cast<std::int64_t>(k);
            }
        }

        const tensor<T, D> ut = transpose_last(f.u), v = transpose_last(f.vh);
        const tensor<T, D> scale = on_device_of(a, inverse);
        tensor<T, D> x = v.matmul(ut.matmul(rhs) * scale);
        const tensor<T, D> error = rhs - a.detach().matmul(x);
        tensor<T, D> residuals = squared_column_sums(error);
        require_finite_tensor(where, x, am.count, false);
        require_finite_tensor(where, residuals, am.count, false);
        if (vector) x = x.squeeze(1).copy();

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a, b)) {
                const tensor<T, D> pinv = (v * transpose_last(scale)).matmul(ut);          // n x m
                autograd::record(x, "Lstsq", std::array{&a, &b}, {&a, &b},
                    [a = a.detach(), pinv, res = error, sol = vector ? x.detach().unsqueeze(1) : x.detach(), vector,
                     deficient, na = a.requires_grad(), nb = b.requires_grad()](const tensor<T, D>& g) {
                        if (deficient) log::raise<log::code::lstsq_rank_deficient>("backward()");
                        const tensor<T, D> gx = vector ? g.unsqueeze(1) : g;
                        const tensor<T, D> z = transpose_last(pinv).matmul(gx);              // the gradient of b
                        autograd::grad_list<T, D> out(2);
                        if (nb) out[1] = vector ? z.squeeze(1).copy() : z;
                        if (na) {
                            const tensor<T, D> projected = gx - pinv.matmul(a.matmul(gx));
                            out[0] = res.matmul(transpose_last(pinv.matmul(z)))
                                   + transpose_last(pinv).matmul(sol).matmul(transpose_last(projected))
                                   - z.matmul(transpose_last(sol));
                        }
                        return out;
                    });
            }
        }
        const tensor<T, D> res = vector ? residuals.squeeze(0).copy() : residuals;
        backend::note(used);                                           // report the backend of the decomposition
        return lstsq_result<T, D>{x, res, on_device_of(a, ranks), f.s};
    }
}
