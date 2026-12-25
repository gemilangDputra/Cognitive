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
    template<backend::selector B, typename T>
    lstsq_result<T> lstsq_impl(const tensor<T>& a, const tensor<T>& b, const std::optional<T>& rcond, std::string_view where) {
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
        const tensor<T> rhs = packed(vector ? b.detach().unsqueeze(1) : b.detach());
        const std::size_t r = rhs.shape().back();
        {
            const auto in = rhs.request_read();
            require_finite_input(where, in.data() + rhs.offset(), m * r, am.count);
        }

        const svd_result<T> f = svd_impl<B>(a.detach(), where);        // also checks that a is finite
        const backend::kind used = backend::last_used();

        tensor<std::int64_t> ranks = tensor<std::int64_t>::zeros(am.batch);
        tensor<T> inverse = tensor<T>::zeros(batched(am.batch, {k, std::size_t{1}}));   // 1 / s, 0 if negligible
        bool deficient = false;
        if (k > 0 && am.count > 0) {
            const auto in = f.s.request_read();
            auto wr = ranks.request_write();
            auto wi = inverse.request_write();
            const T factor = rcond ? *rcond : static_cast<T>(static_cast<T>(std::max(m, n)) * properties::epsilon<T>());
            for (std::size_t i = 0; i < am.count; ++i) {
                const T* s = in.data() + f.s.offset() + i * k;
                const std::int64_t count = invert_singular_values(s, k, factor, wi.data() + i * k);
                wr.data()[i] = count;
                deficient = deficient || count != static_cast<std::int64_t>(k);
            }
        }

        const tensor<T> ut = transpose_last(f.u), v = transpose_last(f.vh);
        tensor<T> x = v.matmul(ut.matmul(rhs) * inverse);
        const tensor<T> error = rhs - a.detach().matmul(x);
        tensor<T> residuals = tensor<T>::zeros(batched(am.batch, {r}));
        {
            const tensor<T> pe = packed(error), px = packed(x);
            const auto in = pe.request_read();
            auto write = residuals.request_write();
            column_squared_sums(in.data() + pe.offset(), m, r, am.count, write.data());
            const auto solved = px.request_read();
            require_finite_result(where, solved.data() + px.offset(), n * r, am.count);
            require_finite_result(where, write.data(), r, am.count);
        }
        if (vector) x = x.squeeze(1).copy();

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a, b)) {
                const tensor<T> pinv = (v * transpose_last(inverse)).matmul(ut);          // n x m
                autograd::record(x, "Lstsq", std::array{&a, &b}, {&a, &b},
                    [a = a.detach(), pinv, res = error, sol = vector ? x.detach().unsqueeze(1) : x.detach(), vector,
                     deficient, na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                        if (deficient) log::raise<log::code::lstsq_rank_deficient>("backward()");
                        const tensor<T> gx = vector ? g.unsqueeze(1) : g;
                        const tensor<T> z = transpose_last(pinv).matmul(gx);              // the gradient of b
                        autograd::grad_list<T> out(2);
                        if (nb) out[1] = vector ? z.squeeze(1).copy() : z;
                        if (na) {
                            const tensor<T> projected = gx - pinv.matmul(a.matmul(gx));
                            out[0] = res.matmul(transpose_last(pinv.matmul(z)))
                                   + transpose_last(pinv).matmul(sol).matmul(transpose_last(projected))
                                   - z.matmul(transpose_last(sol));
                        }
                        return out;
                    });
            }
        }
        tensor<T> res = vector ? residuals.squeeze(0).copy() : residuals;
        backend::note(used);                                           // report the backend of the decomposition
        return lstsq_result<T>{x, res, ranks, f.s};
    }
}
