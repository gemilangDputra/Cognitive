#pragma once

#include <cstddef>
#include <string_view>

#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/geometry/broadcast.hpp>

/**
 * @file matmul_plan.hpp
 * @brief The shape logic of a matrix product, separate from any kernel.
 *
 * Numpy `@` rules: 1-d operands act as a row (left) or column (right) vector
 * and are dropped from the result; leading dimensions are batch dimensions
 * that broadcast. The plan holds the sizes and strides every kernel (native
 * or BLAS) needs, so kernels never repeat this validation.
 */

namespace cognitive::detail {
    struct matmul_plan {
        bool a_vec = false, b_vec = false;
        std::size_t M = 0, N = 0, K = 0;
        // Element strides of each matrix: A is M x K, B is K x N.
        std::size_t a_row = 0, a_col = 0, b_row = 0, b_col = 0;
        shape_t batch, a_batch_stride, b_batch_stride, out_batch_stride;
        shape_t out_shape;
    };

    inline matmul_plan make_matmul_plan(const shape_t& a_shape, const shape_t& a_stride,
                                        const shape_t& b_shape, const shape_t& b_stride,
                                        std::string_view where) {
        if (a_shape.empty() || b_shape.empty()) {
            log::raise<log::code::matmul_ndim>(where, shape_text(a_shape), shape_text(b_shape));
        }
        matmul_plan p;
        p.a_vec = a_shape.size() == 1;
        p.b_vec = b_shape.size() == 1;

        // Vectors become matrices: a -> (1, K), b -> (K, 1) (stride 0 on the added dimension).
        shape_t as = a_shape, ast = a_stride, bs = b_shape, bst = b_stride;
        if (p.a_vec) { as.insert(as.begin(), 1); ast.insert(ast.begin(), 0); }
        if (p.b_vec) { bs.push_back(1); bst.push_back(0); }

        p.M = as[as.size() - 2];
        p.K = as.back();
        const std::size_t kb = bs[bs.size() - 2];
        p.N = bs.back();
        if (p.K != kb) {
            log::raise<log::code::matmul_inner>(where, shape_text(a_shape), shape_text(b_shape), p.K, kb);
        }
        p.a_row = ast[ast.size() - 2]; p.a_col = ast.back();
        p.b_row = bst[bst.size() - 2]; p.b_col = bst.back();

        const shape_t a_batch(as.begin(), as.end() - 2), b_batch(bs.begin(), bs.end() - 2);
        p.batch = shape::broadcast_shapes(a_batch, b_batch, where);
        p.a_batch_stride = shape::broadcast_stride(a_batch, shape_t(ast.begin(), ast.end() - 2), p.batch, where);
        p.b_batch_stride = shape::broadcast_stride(b_batch, shape_t(bst.begin(), bst.end() - 2), p.batch, where);

        // Every batch writes one M x N block; blocks follow each other.
        p.out_batch_stride.resize(p.batch.size());
        std::size_t running = p.M * p.N;
        for (std::size_t i = p.batch.size(); i-- > 0;) {
            p.out_batch_stride[i] = running;
            running *= p.batch[i];
        }

        p.out_shape = p.batch;
        if (!p.a_vec) p.out_shape.push_back(p.M);
        if (!p.b_vec) p.out_shape.push_back(p.N);
        return p;
    }
}
