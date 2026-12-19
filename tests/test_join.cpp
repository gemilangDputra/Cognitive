// cat and stack: values, layouts, views as inputs, errors, gradients, the member forms and the in-place forms.
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace autograd = cognitive::autograd;

static tensor<double> data(shape_t shape, double shift = 0.37) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = 0.5 + static_cast<double>(i) * 0.25 + shift;
    return tensor<double>::from_flat(std::move(shape), v);
}

int main() {
    cognitive::log::set_level(spdlog::level::off);

    const tensor<int> a({{1, 2, 3}, {4, 5, 6}});         // {2, 3}
    const tensor<int> b({{7, 8, 9}});                     // {1, 3}
    const tensor<int> c({{10, 11}, {12, 13}});            // {2, 2}

    // ---- cat ----------------------------------------------------------------------------------------
    {
        auto r = cognitive::cat({a, b}, 0);               // braced list
        CHECK(r.shape() == (shape_t{3, 3}));
        CHECK_VALUES(r, {1, 2, 3, 4, 5, 6, 7, 8, 9});
        CHECK(!r.shares_storage_with(a));                 // a join is not a view
    }
    {
        auto r = cognitive::cat({a, c}, 1);               // along dimension 1: the destination slices are not contiguous
        CHECK(r.shape() == (shape_t{2, 5}));
        CHECK_VALUES(r, {1, 2, 3, 10, 11, 4, 5, 6, 12, 13});
        CHECK_VALUES(cognitive::cat({a, c}, -1), {1, 2, 3, 10, 11, 4, 5, 6, 12, 13});   // negative dim
    }
    {
        const std::vector<tensor<int>> parts{a, a, a};    // vector and span forms
        CHECK(cognitive::cat(parts, 0).shape() == (shape_t{6, 3}));
        CHECK(cognitive::cat(std::span<const tensor<int>>(parts), 1).shape() == (shape_t{2, 9}));
    }
    {
        CHECK_VALUES(a.cat(c, 1), {1, 2, 3, 10, 11, 4, 5, 6, 12, 13});             // member, one tensor
        CHECK_VALUES(a.cat({a, a}, 0), {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6});   // braced list
        const std::vector<tensor<int>> more{b, b};
        CHECK(a.cat(more, 0).shape() == (shape_t{4, 3}));                          // vector converts to span
    }
    {   // inputs that are views: a transposed tensor (not contiguous) and a slice
        auto at = a.transpose(0, 1);                      // {3, 2}
        auto r = cognitive::cat({at, c}, 0);              // {5, 2}
        CHECK(r.shape() == (shape_t{5, 2}));
        CHECK_VALUES(r, {1, 4, 2, 5, 3, 6, 10, 11, 12, 13});
        auto s = cognitive::cat({a.slice(1, 1, 3), c}, 1);                          // {2, 2} then {2, 2}
        CHECK_VALUES(s, {2, 3, 10, 11, 5, 6, 12, 13});
    }
    {   // a column-major input gives the same values
        auto col = tensor<int>::from_flat({2, 3}, std::vector<int>{1, 2, 3, 4, 5, 6}, cognitive::layout::column_major);
        CHECK_VALUES(cognitive::cat({col, c}, 1), {1, 2, 3, 10, 11, 4, 5, 6, 12, 13});
        CHECK_VALUES(cognitive::cat({a, col}, 0), {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6});
    }
    {   // a tensor with no elements along the joined dimension
        auto none = tensor<int>::zeros({0, 3});
        auto r = cognitive::cat({none, a}, 0);
        CHECK(r.shape() == (shape_t{2, 3}));
        CHECK_VALUES(r, {1, 2, 3, 4, 5, 6});
        CHECK(cognitive::cat({none, none}, 0).shape() == (shape_t{0, 3}));
    }

    // ---- stack --------------------------------------------------------------------------------------
    {
        const tensor<int> u({{1, 2, 3}, {4, 5, 6}});
        const tensor<int> v({{7, 8, 9}, {10, 11, 12}});
        auto s0 = cognitive::stack({u, v}, 0);
        CHECK(s0.shape() == (shape_t{2, 2, 3}));
        CHECK_VALUES(s0, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        auto s1 = cognitive::stack({u, v}, 1);
        CHECK(s1.shape() == (shape_t{2, 2, 3}));
        CHECK_VALUES(s1, {1, 2, 3, 7, 8, 9, 4, 5, 6, 10, 11, 12});
        auto s2 = cognitive::stack({u, v}, 2);
        CHECK(s2.shape() == (shape_t{2, 3, 2}));
        CHECK_VALUES(s2, {1, 7, 2, 8, 3, 9, 4, 10, 5, 11, 6, 12});
        CHECK_VALUES(cognitive::stack({u, v}, -1), {1, 7, 2, 8, 3, 9, 4, 10, 5, 11, 6, 12});   // same as dim 2
        CHECK_VALUES(u.stack(v, 0), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        CHECK(u.stack({v, v}, 1).shape() == (shape_t{2, 3, 3}));
        CHECK(!s0.shares_storage_with(u));
        // 0-d and 1-d inputs
        auto p = tensor<int>::full({}, 5);
        auto q = tensor<int>::full({}, 6);
        CHECK(cognitive::stack({p, q}).shape() == (shape_t{2}));
        CHECK_VALUES(cognitive::stack({p, q}), {5, 6});
        auto row = tensor<int>::from_flat({3}, std::vector<int>{1, 2, 3});
        CHECK(cognitive::stack({row, row, row}, 0).shape() == (shape_t{3, 3}));
        CHECK(cognitive::stack({row, row}, 1).shape() == (shape_t{3, 2}));
        // views as inputs
        CHECK_VALUES(cognitive::stack({u.transpose(0, 1), u.transpose(0, 1)}, 0), {1, 4, 2, 5, 3, 6, 1, 4, 2, 5, 3, 6});
    }

    // ---- errors -------------------------------------------------------------------------------------
    {
        const std::vector<tensor<int>> none;
        CHECK_THROWS(cognitive::cat(none, 0), std::invalid_argument);                       // nothing to join
        CHECK_THROWS(cognitive::stack(none, 0), std::invalid_argument);
        CHECK_THROWS(cognitive::cat({tensor<int>::full({}, 1), tensor<int>::full({}, 2)}, 0), std::invalid_argument);   // 0-d
        CHECK_THROWS(cognitive::cat({a, tensor<int>::zeros({3})}, 0), std::invalid_argument);        // different rank
        CHECK_THROWS(cognitive::cat({a, c}, 0), std::invalid_argument);                    // 3 vs 2 columns
        CHECK_THROWS(cognitive::cat({a, b}, 1), std::invalid_argument);                    // 2 vs 1 rows
        CHECK_THROWS(cognitive::stack({a, b}, 0), std::invalid_argument);                  // shapes must be equal
        CHECK_THROWS(cognitive::cat({a, a}, 2), std::out_of_range);                        // dim out of range
        CHECK_THROWS(cognitive::cat({a, a}, -3), std::out_of_range);
        CHECK_THROWS(cognitive::stack({a, a}, 3), std::out_of_range);                      // valid: 0..2 for 2-d inputs
        CHECK(cognitive::stack({a, a}, 2).shape() == (shape_t{2, 3, 2}));           // dim == ndim is valid
    }

    // ---- gradients ----------------------------------------------------------------------------------
    {
        auto x = data({2, 3});
        auto y = data({2, 2}, 1.1);
        x.set_requires_grad(true);
        y.set_requires_grad(true);
        auto w = data({2, 5}, 0.9);
        auto joined = cognitive::cat({x, y}, 1);
        CHECK(joined.grad_fn_name() == "Cat");
        (joined * w).sum().backward();
        CHECK(test::same_values(*x.grad(), w.slice(1, 0, 3)));
        CHECK(test::same_values(*y.grad(), w.slice(1, 3, 5)));
    }
    {
        auto x = data({2, 3});
        auto y = data({2, 3}, 1.1);
        x.set_requires_grad(true);
        y.set_requires_grad(true);
        auto w = data({2, 2, 3}, 0.9);
        auto stacked = cognitive::stack({x, y}, 1);                  // {2, 2, 3}
        CHECK(stacked.grad_fn_name() == "Stack");
        (stacked * w).sum().backward();
        CHECK(test::same_values(*x.grad(), w.select(1, 0)));
        CHECK(test::same_values(*y.grad(), w.select(1, 1)));
    }
    {   // only the input that needs a gradient gets one
        auto x = data({2, 3});
        auto y = data({2, 3}, 1.1);
        x.set_requires_grad(true);
        auto w = data({4, 3}, 0.9);
        (cognitive::cat({x, y}, 0) * w).sum().backward();
        CHECK(test::same_values(*x.grad(), w.slice(0, 0, 2)));
        CHECK(!y.grad().has_value());
    }
    {   // the same tensor twice: the gradients add up
        auto x = data({2, 3});
        x.set_requires_grad(true);
        auto w = data({2, 6}, 0.9);
        (cognitive::cat({x, x}, 1) * w).sum().backward();
        CHECK(test::same_values(*x.grad(), w.slice(1, 0, 3) + w.slice(1, 3, 6)));
    }
    {   // an input with no elements gets an empty gradient, the others the right slice
        auto none = tensor<double>::zeros({0, 3});
        none.set_requires_grad(true);
        auto x = data({2, 3});
        x.set_requires_grad(true);
        auto w = data({2, 3}, 0.9);
        (cognitive::cat({none, x}, 0) * w).sum().backward();
        CHECK(test::same_values(*x.grad(), w));
    }
    {   // no_grad: nothing is recorded
        auto x = data({2, 3});
        x.set_requires_grad(true);
        autograd::no_grad_guard off;
        CHECK(!cognitive::cat({x, x}, 0).requires_grad());
        CHECK(!cognitive::stack({x, x}, 0).requires_grad());
    }
    {   // a join of tensors that need no gradient needs none
        auto x = data({2, 3});
        CHECK(!cognitive::cat({x, x}, 0).requires_grad());
    }

    // ---- in place: the handle becomes the result ----------------------------------------------------
    {
        auto t = a;
        auto other = a;
        CHECK(&t.cat_(b, 0) == &t);
        CHECK(t.shape() == (shape_t{3, 3}));
        CHECK_VALUES(t, {1, 2, 3, 4, 5, 6, 7, 8, 9});
        CHECK(other.shape() == (shape_t{2, 3}));                     // other handles keep the old tensor
        CHECK(!t.shares_storage_with(other));
        t.cat_({t, t}, 1);
        CHECK(t.shape() == (shape_t{3, 9}));
        const std::vector<tensor<int>> pair{b, b};
        auto u = b;
        u.cat_(pair, 0);
        CHECK(u.shape() == (shape_t{3, 3}));
    }
    {
        auto t = a;
        CHECK(&t.stack_(a, 0) == &t);
        CHECK(t.shape() == (shape_t{2, 2, 3}));
        t.stack_({t, t}, -1);
        CHECK(t.shape() == (shape_t{2, 2, 3, 3}));
        CHECK_THROWS(t.stack_(a, 0), std::invalid_argument);          // a failed in-place join leaves the handle unchanged
        CHECK(t.shape() == (shape_t{2, 2, 3, 3}));
        auto fixed = a;
        CHECK_THROWS(fixed.cat_(c, 0), std::invalid_argument);
    }

    return test::exit_code();
}
