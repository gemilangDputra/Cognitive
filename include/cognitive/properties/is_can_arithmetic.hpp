#pragma once

/**
 * @file is_can_arithmetic.hpp
 * @brief Umbrella for the arithmetic duck-typing concepts.
 *
 * The concepts used to live in this one file; they are now split by topic and
 * this header only includes the parts, so existing includes keep working:
 *
 *   is_can_binary.hpp    can_add, can_sub, can_mul, can_div
 *   is_can_unary.hpp     can_neg
 *   is_can_compare.hpp   can_equal, can_less, can_not_equal, ..., truthy, bit operators
 *   is_can_cast.hpp      can_cast, can_print, keeps_fraction
 *   is_number_like.hpp   number_like, fractional_number, whole_number, can_mean
 *   is_can_math.hpp      can_order, can_abs, can_sign, can_square, can_float_math
 */

#include <cognitive/properties/is_can_binary.hpp>
#include <cognitive/properties/is_can_cast.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_can_unary.hpp>
#include <cognitive/properties/is_number_like.hpp>
