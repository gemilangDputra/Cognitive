// transpose_, permute_, slice_, select_, unsqueeze_, squeeze_, expand_, reshape_, flatten_, diagonal_.
#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::slice;
using cognitive::tensor;
namespace autograd = cognitive::autograd;

int main() {
    cognitive::log::set_level(spdlog::level::off);

    tensor<int> base({{1, 2, 3}, {4, 5, 6}});

    // The handle becomes the view; other handles and the elements are untouched.
    {
        auto t = base;
        auto other = base;
        CHECK(&t.transpose_(0, 1) == &t);
        CHECK(t.shape() == (shape_t{3, 2}));
        CHECK(other.shape() == (shape_t{2, 3}));
        CHECK(t.shares_storage_with(other));
        CHECK_VALUES(t, {1, 4, 2, 5, 3, 6});
        t(0, 1) = 40;                                  // writes through to the shared storage
        CHECK(base.at({1, 0}) == 40);
        base(1, 0) = 4;
    }
    {
        auto t = base;
        t.slice_(1, 1, 3);
        CHECK(t.shape() == (shape_t{2, 2}));
        CHECK_VALUES(t, {2, 3, 5, 6});
        t.slice_(0, slice{1, 2});
        CHECK_VALUES(t, {5, 6});
        t.select_(0, 0);
        CHECK(t.shape() == (shape_t{2}));
        CHECK_VALUES(t, {5, 6});
        t.unsqueeze_(0);
        CHECK(t.shape() == (shape_t{1, 2}));
        t.squeeze_();
        CHECK(t.shape() == (shape_t{2}));
        t.unsqueeze_(1).squeeze_(1);
        CHECK(t.shape() == (shape_t{2}));
        t.expand_({3, 2});
        CHECK(t.shape() == (shape_t{3, 2}));
        CHECK(t.stride()[0] == 0);
    }
    {
        auto t = base;
        t.reshape_({3, 2});
        CHECK_VALUES(t, {1, 2, 3, 4, 5, 6});
        t.reshape_({-1});
        CHECK(t.shape() == (shape_t{6}));
        t.reshape_({1, 2, 3}).permute_({2, 0, 1});
        CHECK(t.shape() == (shape_t{3, 1, 2}));
        t.flatten_(1);
        CHECK(t.shape() == (shape_t{3, 2}));
        CHECK_THROWS(t.flatten_(), std::invalid_argument);            // (3, 2) with strides (1, 3) cannot be one run
        CHECK(t.shape() == (shape_t{3, 2}));
        auto f = base;
        f.flatten_();
        CHECK(f.shape() == (shape_t{6}));
        auto sq = tensor<int>({{1, 2}, {3, 4}});
        sq.diagonal_();
        CHECK_VALUES(sq, {1, 4});
    }

    // A failing call leaves the handle exactly as it was.
    {
        auto t = base;
        CHECK_THROWS(t.slice_(0, 0, 100), std::out_of_range);
        CHECK_THROWS(t.transpose_(0, 5), std::out_of_range);
        CHECK_THROWS(t.reshape_({4, 4}), std::invalid_argument);
        CHECK(t.shape() == (shape_t{2, 3}));
        auto d = base;
        d.diagonal_();
        CHECK_THROWS(d.diagonal_(), std::invalid_argument);               // 1-d has no diagonal
        CHECK(d.shape() == (shape_t{2}));
    }
    {
        auto t = base;
        t.transpose_(0, 1);
        CHECK_THROWS(t.reshape_({6}), std::exception);                    // a transpose cannot be flattened as a view
        CHECK(t.shape() == (shape_t{3, 2}));
    }

    // Const views stay const, and the autograd graph follows the handle.
    {
        const tensor<int> c({{1, 2}, {3, 4}});
        auto v = c.view();
        v.transpose_(0, 1);
        CHECK(v.is_read_only());
        CHECK_THROWS(v(0, 0) = 1, std::exception);
    }
    {
        tensor<double> w({{1.0, 2.0}, {3.0, 4.0}}, autograd::requires_grad);
        auto v = w;
        v.transpose_(0, 1);
        CHECK(v.requires_grad() && !v.is_leaf());
        (v * tensor<double>({{1.0, 0.0}, {0.0, 0.0}})).sum().backward();
        CHECK(test::same_values(*w.grad(), {1, 0, 0, 0}));
        auto u = tensor<double>({{1.0, 2.0}, {3.0, 4.0}}, autograd::requires_grad);
        auto uv = u;
        uv.slice_(1, 1, 2);
        (uv * 3.0).sum().backward();
        CHECK(test::same_values(*u.grad(), {0, 3, 0, 3}));
    }
    return test::exit_code();
}
