// Every constructor and factory has a requires_grad variant.
#include <cstddef>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace autograd = cognitive::autograd;

template<class Make>
static void expect_leaf(const Make& make, const shape_t& shape) {
    tensor<double> t = make();
    CHECK(t.requires_grad());
    CHECK(t.is_leaf());
    CHECK(t.shape() == shape);
    CHECK(!t.grad().has_value());
}

static void every_factory() {
    cognitive::log::set_level(spdlog::level::off);
    const tensor<double> like = tensor<double>::ones({2, 3});
    const std::vector<double> flat{1, 2, 3, 4, 5, 6};

    expect_leaf([] { return tensor<double>({1.0, 2.0}, autograd::requires_grad); }, {2});
    expect_leaf([] { return tensor<double>({{1.0, 2.0}, {3.0, 4.0}}, autograd::requires_grad); }, {2, 2});
    expect_leaf([] { return tensor<double>({{{1.0, 2.0}, {3.0, 4.0}}}, autograd::requires_grad); }, {1, 2, 2});
    expect_leaf([] { return tensor<double>::empty({2, 2}, autograd::requires_grad); }, {2, 2});
    expect_leaf([] { return tensor<double>::full({2}, 3.0, autograd::requires_grad); }, {2});
    expect_leaf([] { return tensor<double>::zeros({4}, autograd::requires_grad); }, {4});
    expect_leaf([] { return tensor<double>::ones({1, 4}, autograd::requires_grad); }, {1, 4});

    expect_leaf([&] { return tensor<double>::empty_like(like, autograd::requires_grad); }, {2, 3});
    expect_leaf([&] { return tensor<double>::zeros_like(like, autograd::requires_grad); }, {2, 3});
    expect_leaf([&] { return tensor<double>::ones_like(like, autograd::requires_grad); }, {2, 3});
    expect_leaf([&] { return tensor<double>::full_like(like, 7.0, autograd::requires_grad); }, {2, 3});

    expect_leaf([] { return tensor<double>::eye(3, autograd::requires_grad); }, {3, 3});
    expect_leaf([] { return tensor<double>::eye(2, 4, autograd::requires_grad); }, {2, 4});
    expect_leaf([&] { return tensor<double>::from_flat({2, 3}, flat, autograd::requires_grad); }, {2, 3});
    expect_leaf([&] { return tensor<double>::from_flat({3, 2}, flat, autograd::requires_grad, cognitive::layout::column_major); }, {3, 2});

    expect_leaf([] { return tensor<double>::arange(4.0, autograd::requires_grad); }, {4});
    expect_leaf([] { return tensor<double>::arange(1.0, 4.0, autograd::requires_grad); }, {3});
    expect_leaf([] { return tensor<double>::arange(0.0, 1.0, 0.25, autograd::requires_grad); }, {4});
    expect_leaf([] { return tensor<double>::linspace(0.0, 1.0, 5, autograd::requires_grad); }, {5});
    expect_leaf([] { return tensor<double>::linspace(0.0, 1.0, 5, false, autograd::requires_grad); }, {5});

    expect_leaf([] { return tensor<double>::rand({3}, autograd::requires_grad); }, {3});
    expect_leaf([] { return tensor<double>::rand({3}, -1.0, 1.0, autograd::requires_grad); }, {3});
    expect_leaf([] { return tensor<double>::randn({2, 2}, autograd::requires_grad); }, {2, 2});
    expect_leaf([] { return tensor<double>::randn({2, 2}, 5.0, 2.0, autograd::requires_grad); }, {2, 2});
}

static void values_are_unchanged() {
    auto e = tensor<double>::eye(2, 3, autograd::requires_grad);
    CHECK_EQ(e.at({0, 0}), 1.0);
    CHECK_EQ(e.at({1, 1}), 1.0);
    CHECK_EQ(e.at({0, 2}), 0.0);

    auto a = tensor<double>::arange(0.0, 1.0, 0.25, autograd::requires_grad);
    CHECK_EQ(a.at({2}), 0.5);

    auto l = tensor<double>::linspace(0.0, 1.0, 5, autograd::requires_grad);
    CHECK_EQ(l.at({4}), 1.0);

    auto r = tensor<double>::rand({100}, 2.0, 3.0, autograd::requires_grad);
    bool in_range = true;
    for (std::size_t i = 0; i < 100; ++i) in_range = in_range && r.at({i}) >= 2.0 && r.at({i}) < 3.0;
    CHECK(in_range);
}

static void gradients_flow() {
    auto w = tensor<double>::full_like(tensor<double>::zeros({2, 2}), 3.0, autograd::requires_grad);
    (w * w).sum().backward();
    CHECK_EQ(w.grad()->at({1, 1}), 6.0);

    auto x = tensor<float>::arange(3.f, autograd::requires_grad);
    (x * 2.f).sum().backward();
    CHECK_EQ(x.grad()->at({2}), 2.f);
}

static void integers_cannot_track() {
    cognitive::log::set_level(spdlog::level::off);
    CHECK_THROWS(tensor<int>::zeros({2}, autograd::requires_grad), std::invalid_argument);
    CHECK_THROWS(tensor<int>::arange(3, autograd::requires_grad), std::invalid_argument);
    CHECK_THROWS(tensor<int>::randint(0, 5, {2}, autograd::requires_grad), std::invalid_argument);
    CHECK_THROWS(tensor<int>::eye(2, autograd::requires_grad), std::invalid_argument);
    // the plain forms still work
    CHECK(!tensor<int>::zeros({2}).requires_grad());
}

int main() {
    every_factory();
    values_are_unchanged();
    gradients_flow();
    integers_cannot_track();
    return test::exit_code();
}
