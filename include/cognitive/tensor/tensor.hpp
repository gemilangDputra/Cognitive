#pragma once

/**
 * @file tensor.hpp
 * @brief The whole tensor API: the tensor (`core.hpp`) plus every operation.
 *
 * Include this when you want all of it at once. Every part is also usable on its own, and that
 * is what the library headers do: `<cognitive/tensor/core.hpp>` is the tensor without mathematics
 * and each `<cognitive/ops/x.hpp>` adds one operation on top of it. They include exactly what
 * they use, so each compiles and links alone (checked by the `cognitive_header_check` and
 * `cognitive_standalone_check` CMake targets).
 */

#include <cognitive/tensor/core.hpp>

// Operations, one file per responsibility.
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/inplace.hpp>
#include <cognitive/ops/compare.hpp>
#include <cognitive/ops/logical.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/extrema.hpp>
#include <cognitive/ops/arg_extrema.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/ops/factorizations.hpp>
#include <cognitive/ops/eigenvalues.hpp>
#include <cognitive/ops/matrix_properties.hpp>
#include <cognitive/ops/lstsq.hpp>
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
