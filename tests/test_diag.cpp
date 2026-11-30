// eye(n, m, k), diag(values, k), diag(tensor, k), diagonal views.
#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace autograd = cognitive::autograd;

int main() {
    cognitive::log::set_level(spdlog::level::off);

    // eye keeps working as before ...
    CHECK_VALUES(tensor<double>::eye(2), {1, 0, 0, 1});
    CHECK(tensor<double>::eye(2, 3).shape() == (shape_t{2, 3}));
    CHECK_VALUES(tensor<int>::eye(2, 3), {1, 0, 0, 0, 1, 0});
    // ... and takes a diagonal offset.
    CHECK_VALUES(tensor<int>::eye(3, 4, 1), {0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
    CHECK_VALUES(tensor<int>::eye(4, 3, -1), {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1});
    CHECK_VALUES(tensor<int>::eye(2, 2, 5), {0, 0, 0, 0});            // offset past the edge: all zeros
    CHECK_VALUES(tensor<int>::eye(2, 2, -5), {0, 0, 0, 0});
    CHECK(tensor<double>::eye(0).size() == 0);
    {
        auto e = tensor<double>::eye(3, 3, 0, autograd::requires_grad);
        CHECK(e.requires_grad());
        auto c = tensor<double>::eye(3, 3, 1, cognitive::layout::column_major);
        CHECK(c.layout() == cognitive::layout::column_major);
        CHECK_VALUES(c, {0, 1, 0, 0, 0, 1, 0, 0, 0});
        auto f = cognitive::eye<float>(2);
        CHECK_VALUES(f, {1, 0, 0, 1});
        CHECK_VALUES(cognitive::eye<float>(2, 3, 1), {0, 1, 0, 0, 0, 1});
    }

    // diag from values
    CHECK_VALUES(tensor<int>::diag({1, 2, 3}), {1, 0, 0, 0, 2, 0, 0, 0, 3});
    CHECK(tensor<int>::diag({1, 2, 3}, 1).shape() == (shape_t{4, 4}));
    CHECK_VALUES(tensor<int>::diag({1, 2}, 1), {0, 1, 0, 0, 0, 2, 0, 0, 0});
    CHECK_VALUES(tensor<int>::diag({1, 2}, -1), {0, 0, 0, 1, 0, 0, 0, 2, 0});

    // diag(tensor): 1-d -> matrix, 2-d -> its diagonal
    {
        tensor<double> v({4.0, 5.0});
        CHECK_VALUES(tensor<double>::diag(v), {4, 0, 0, 5});
        CHECK_VALUES(cognitive::diag(v, 1), {0, 4, 0, 0, 0, 5, 0, 0, 0});
        tensor<double> m({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
        CHECK_VALUES(tensor<double>::diag(m), {1, 5, 9});
        CHECK_VALUES(tensor<double>::diag(m, 1), {2, 6});
        CHECK_VALUES(tensor<double>::diag(m, -2), {7});
        CHECK_VALUES(m.transpose(0, 1).diagonal(1), {4, 8});          // view of a view
        CHECK_THROWS(tensor<double>::diag(tensor<double>::zeros({2, 2, 2})), std::invalid_argument);
        // a view-fed 1-d input (stride 2)
        tensor<double> w({1.0, 2.0, 3.0, 4.0});
        CHECK_VALUES(tensor<double>::diag(w.slice(0, cognitive::slice{0, 4, 2})), {1, 0, 0, 3});
    }

    // diagonal is a writable view
    {
        auto m = tensor<int>::zeros({3, 3});
        m.diagonal().fill(7);
        m.diagonal(1).fill(2);
        CHECK_VALUES(m, {7, 2, 0, 0, 7, 2, 0, 0, 7});
        auto d = m.diagonal(-1);
        CHECK(d.size() == 2 && d.shares_storage_with(m));
        const tensor<int>& cm = m;
        CHECK(cm.diagonal().is_read_only());
        CHECK_THROWS(tensor<int>::zeros({2, 2, 2}).diagonal(), std::invalid_argument);
        CHECK(tensor<int>::zeros({2, 3}).diagonal(5).size() == 0);
    }

    // gradients flow through diag and diagonal
    {
        tensor<double> v({1.0, 2.0}, autograd::requires_grad);
        tensor<double> w({{1, 2}, {3, 4}});
        auto loss = (tensor<double>::diag(v) * w).sum();
        loss.backward();
        CHECK_VALUES(*v.grad(), {1, 4});

        tensor<double> m({{1, 2}, {3, 4}}, autograd::requires_grad);
        tensor<double>::diag(m).sum().backward();
        CHECK_VALUES(*m.grad(), {1, 0, 0, 1});
    }
    return test::exit_code();
}
