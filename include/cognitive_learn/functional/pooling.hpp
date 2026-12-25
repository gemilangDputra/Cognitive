#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file pool.hpp
 * @brief `max_pool{1,2,3}d` and `avg_pool{1,2,3}d` with autograd.
 *
 *     auto y = cognitive::max_pool2d(x, {.kernel = {2, 2}});          // x {N, C, H, W} or {C, H, W}
 *     auto y = cognitive::avg_pool1d<backend::onednn>(x, {.kernel = {3}, .stride = {1}, .padding = {1}});
 *
 * Backends: `automatic` (oneDNN for float inputs that are large enough, else native), `native`, `onednn`
 * (strict). BLAS, Eigen and LAPACK have no pooling and report an error. The backward pass runs on the
 * kernel that ran the forward pass. The gradient of a max goes to the first largest element of a window.
 */

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive_learn/kernel/onednn/pool_onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive_learn/functional/pool_plan.hpp>
#include <cognitive_learn/kernel/native/pool_native.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/numeric_traits.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/impl/pooling.hpp>

namespace cognitive {

#define COGNITIVE_POOL(NAME, D, IS_MAX)                                                                  \
    template<backend::selector B = backend::automatic, typename T>                                       \
    tensor<T> NAME(const tensor<T>& x, const pool_options<D>& options = {}) {                            \
        return detail::pool_nd<D, B>(x, options, IS_MAX, #NAME "()");                                    \
    }
    COGNITIVE_POOL(max_pool1d, 1, true)
    COGNITIVE_POOL(max_pool2d, 2, true)
    COGNITIVE_POOL(max_pool3d, 3, true)
    COGNITIVE_POOL(avg_pool1d, 1, false)
    COGNITIVE_POOL(avg_pool2d, 2, false)
    COGNITIVE_POOL(avg_pool3d, 3, false)
#undef COGNITIVE_POOL
}
