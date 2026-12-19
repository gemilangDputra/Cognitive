#pragma once

/**
 * @file core.hpp
 * @brief The tensor itself: the class and the definitions every tensor needs, without the mathematics.
 *
 * `core.hpp` is what a feature header (`ops/matmul.hpp`, `ops/arithmetic.hpp`, `io/print.hpp`, ...)
 * includes, so that each of them works on its own: including `<cognitive/ops/matmul.hpp>` alone is
 * enough to create tensors and multiply them. Nothing has to come through an umbrella header.
 *
 * It holds the class (`declaration.hpp`) and the definitions of construction, factories, element
 * access, views, reshape, copy, autograd access, diagonals, joins (`cat`, `stack`) and in-place views, plus `+ - * /`
 * (`ops/arithmetic.hpp`) because the autograd engine adds gradients. The other operations
 * (comparison, reductions, linear algebra, ...) are not here: each lives in its own `ops/` header
 * that includes this one.
 *
 *   core.hpp                the tensor, no mathematics
 *   <cognitive/ops/x.hpp>   core.hpp + the operation x
 *   tensor.hpp              core.hpp + every operation (the whole tensor API)
 *   <cognitive/cognitive.hpp> tensor.hpp + printing, properties, version, config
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
#include <cognitive/tensor/join.hpp>
#include <cognitive/tensor/inplace_views.hpp>

// The autograd engine adds gradients together (`a + b`), so the tensor carries basic arithmetic.
// Keep this include last: arithmetic.hpp includes core.hpp too, and the include guards make either
// of the two headers work as the entry point.
#include <cognitive/ops/arithmetic.hpp>
