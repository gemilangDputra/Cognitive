#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <cognitive/kernel/native/linalg_batch.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/properties/is_can_math.hpp>

/**
 * @file matrix_properties.hpp
 * @brief Implementation behind cognitive/ops/matrix_properties.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    template<typename T>
    tensor<T> trace_impl(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n);
        tensor<T> out = tensor<T>::zeros(am.batch);
        if (k > 0 && am.count > 0) {
            const tensor<T> pa = packed(a);
            const auto in = pa.request_read();
            auto write = out.request_write();
            const T* A = in.data() + pa.offset();
            trace_batch(A, m, n, am.count, write.data());
        }
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Trace", std::array{&a}, [shape = a.shape(), m, n, k](const tensor<T>& g) {
                    tensor<T> grad = tensor<T>::zeros(shape);
                    const tensor<T> pg = packed(g);
                    const auto in = pg.request_read();
                    auto write = grad.request_write();
                    trace_batch_backward(in.data() + pg.offset(), m, n, pg.size(), write.data());
                    autograd::grad_list<T> r;
                    r.emplace_back(grad);
                    return r;
                });
            }
        }
        return out;
    }

    template<backend::selector B, typename T, device::kind D>
    tensor<std::int64_t, D> rank_impl(const tensor<T, D>& a, const std::optional<T>& tolerance, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t k = std::min(am.rows, am.cols);
        tensor<std::int64_t> out = tensor<std::int64_t>::zeros(am.batch);
        if (k > 0 && am.count > 0) {
            const tensor<T> s = packed(svd_impl<B>(a.detach(), where).s.template to<device::kind::cpu>());   // descending
            const auto in = s.request_read();
            auto write = out.request_write();
            for (std::size_t b = 0; b < am.count; ++b) {
                const T* v = in.data() + s.offset() + b * k;
                const T limit = tolerance ? *tolerance
                    : static_cast<T>(static_cast<T>(std::max(am.rows, am.cols)) * properties::epsilon<T>() * v[0]);
                write.data()[b] = count_above(v, k, limit);
            }
        }
        return on_device_of(a, out);
    }

    template<backend::selector B, typename T, device::kind D>
    tensor<T, D> cond_impl(const tensor<T, D>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t k = std::min(am.rows, am.cols);
        if (k == 0) log::raise<log::code::linalg_empty>(where, shape_text(a.shape()));
        tensor<T> out = tensor<T>::zeros(am.batch);
        if (am.count > 0) {
            const tensor<T> s = packed(svd_impl<B>(a.detach(), where).s.template to<device::kind::cpu>());
            std::size_t singular = am.count;
            {
                const auto in = s.request_read();
                auto write = out.request_write();
                for (std::size_t b = 0; b < am.count; ++b) {
                    const T* v = in.data() + s.offset() + b * k;
                    if (T{} < v[k - 1]) write.data()[b] = static_cast<T>(v[0] / v[k - 1]);
                    else if constexpr (std::numeric_limits<T>::has_infinity) write.data()[b] = std::numeric_limits<T>::infinity();
                    else singular = b;                                     // the type cannot say "infinite"
                }
            }
            if (singular != am.count) log::raise<log::code::linalg_result_not_finite>(where, singular);
        }
        return on_device_of(a, out);
    }
}
