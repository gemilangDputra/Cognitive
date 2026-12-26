#pragma once

/**
 * @file cognitive.hpp
 * @brief Umbrella header: include this to use the library.
 */

#include <cognitive/device/kind.hpp>
#include <cognitive/version.hpp>
#include <cognitive/config.hpp>

// core vocabulary
#include <cognitive/geometry/layout.hpp>
#include <cognitive/geometry/slice.hpp>

// reports (errors, warnings, info) and random
#include <cognitive/log/report.hpp>
#include <cognitive/tensor/random.hpp>

// autograd control
#include <cognitive/autograd/mode.hpp>
#include <cognitive/autograd/requires_grad.hpp>

// the tensor (includes its definitions, operators, comparisons, reductions, dot, matmul)
#include <cognitive/tensor/tensor.hpp>

// accelerators and printing
#include <cognitive/backend/selection.hpp>
#include <cognitive/io/print.hpp>
#include <cognitive/io/print_options.hpp>

// save and load (.cten files)
#include <cognitive/io/save.hpp>
#include <cognitive/io/load.hpp>

// properties
#include <cognitive/properties/is_can_arithmetic.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/properties/is_permuted_contiguous.hpp>
