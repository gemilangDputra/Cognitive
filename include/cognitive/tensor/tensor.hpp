#pragma once

/**
 * @file tensor.hpp
 * @brief The public tensor header: the class plus every definition.
 *
 * Include this (or `<cognitive/cognitive.hpp>`). The headers it pulls in are
 * the parts of the implementation, one responsibility each; they include
 * `tensor/declaration.hpp` and exactly what they use, so each compiles alone
 * (checked by the `header_self_contained` CMake target).
 */

#include <cognitive/tensor/declaration.hpp>

// Definitions, one file per responsibility.
#include <cognitive/tensor/constructors.hpp>
#include <cognitive/tensor/factories.hpp>
#include <cognitive/tensor/range_factories.hpp>
#include <cognitive/tensor/random_factories.hpp>
#include <cognitive/tensor/access.hpp>
#include <cognitive/tensor/views.hpp>
#include <cognitive/tensor/reshape.hpp>
#include <cognitive/tensor/copy.hpp>
#include <cognitive/tensor/autograd_api.hpp>
#include <cognitive/tensor/diag.hpp>
#include <cognitive/tensor/inplace_views.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/inplace.hpp>
#include <cognitive/ops/compare.hpp>
#include <cognitive/ops/logical.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/extrema.hpp>
#include <cognitive/ops/arg_extrema.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/ops/norm.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/ops/dot.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/ops/pairwise.hpp>
#include <cognitive/ops/power.hpp>
#include <cognitive/ops/trig.hpp>
#include <cognitive/ops/unary_extra.hpp>
#include <cognitive/ops/clamp.hpp>
#include <cognitive/ops/inplace_math.hpp>
#include <cognitive/ops/functional.hpp>
