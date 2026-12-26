// Construction, factories, copy/move semantics, autograd flags, storage.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive/device/cpu/storage.hpp>

#include "check.hpp"

using cognitive::layout;
using cognitive::shape_t;
using cognitive::tensor;
namespace autograd = cognitive::autograd;

static void nested_lists() {
    tensor<int> v1({1, 2, 3});
    CHECK(v1.shape() == shape_t({3}));
    CHECK(v1.stride() == shape_t({1}));
    CHECK_EQ(v1.at({2}), 3);

    tensor<double> v2({{1, 2, 3}, {4, 5, 6}});
    CHECK(v2.shape() == shape_t({2, 3}));
    CHECK(v2.stride() == shape_t({3, 1}));
    CHECK_EQ(v2.at({1, 0}), 4.0);
    CHECK_EQ(v2.size(), std::size_t{6});

    tensor<int> v3({{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}});
    CHECK(v3.shape() == shape_t({2, 2, 2}));
    CHECK_EQ(v3.at({1, 1, 0}), 7);

    tensor<int> v4({{{{1, 2}, {3, 4}}}});
    CHECK(v4.shape() == shape_t({1, 1, 2, 2}));
    CHECK_EQ(v4.at({0, 0, 1, 0}), 3);

    // Class template argument deduction.
    tensor deduced({{1.5f, 2.5f}, {3.5f, 4.5f}});
    CHECK(deduced.shape() == shape_t({2, 2}));

    // Brace initialisation also works.
    tensor<int> braced{{1, 2}, {3, 4}};
    CHECK_EQ(braced.at({1, 1}), 4);

    // Empty dimensions come from the factories (`{{}, {}}` is ambiguous).
    auto empty_rows = tensor<int>::zeros({2, 0});
    CHECK_EQ(empty_rows.size(), std::size_t{0});

    CHECK_THROWS(tensor<int>({{1, 2}, {3}}), std::invalid_argument);
}

static void factories() {
    auto z = tensor<float>::zeros({2, 3});
    CHECK(z.shape() == shape_t({2, 3}));
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) CHECK_EQ(z.at({i, j}), 0.0f);

    auto o = tensor<int>::ones({4});
    CHECK_EQ(o.at({3}), 1);

    auto f = tensor<double>::full({2, 2}, 2.5);
    CHECK_EQ(f.at({1, 1}), 2.5);

    auto scalar = tensor<double>::full({}, 7.0);
    CHECK_EQ(scalar.ndim(), std::size_t{0});
    CHECK_EQ(scalar.size(), std::size_t{1});
    CHECK_EQ(scalar.at({}), 7.0);

    auto e = tensor<int>::empty({3, 3});
    CHECK_EQ(e.size(), std::size_t{9});

    // Column-major allocation: first dimension is contiguous.
    auto c = tensor<int>::zeros({2, 3}, layout::column_major);
    CHECK(c.stride() == shape_t({1, 2}));
    CHECK(c.layout() == layout::column_major);

    // from_flat takes values in logical order whatever the memory layout.
    const std::vector<int> values{1, 2, 3, 4, 5, 6};
    auto cm = tensor<int>::from_flat({2, 3}, values, layout::column_major);
    CHECK_EQ(cm.at({0, 1}), 2);
    CHECK_EQ(cm.at({1, 0}), 4);
    CHECK_THROWS(tensor<int>::from_flat({2, 2}, values), std::invalid_argument);

    CHECK_THROWS(tensor<int>::zeros({std::numeric_limits<std::size_t>::max(), 2}),
                 std::length_error);
}

static void copy_and_move() {
    tensor<int> a({{1, 2}, {3, 4}});

    // Copying a tensor makes another handle on the same storage ...
    tensor<int> alias(a);
    CHECK(alias.shares_storage_with(a));
    alias.fill(9);
    CHECK_EQ(a.at({0, 0}), 9);
    a.fill(0);
    CHECK_EQ(alias.at({1, 1}), 0);

    // ... and copy() is the deep copy.
    a = tensor<int>({{1, 2}, {3, 4}});
    auto deep = a.copy();
    deep.fill(9);
    CHECK_EQ(a.at({0, 0}), 1);
    CHECK(!deep.shares_storage_with(a));

    tensor<int> assigned = tensor<int>::zeros({1});
    assigned = a;                        // re-points at a's storage
    CHECK(assigned.shape() == shape_t({2, 2}));
    CHECK_EQ(assigned.at({1, 0}), 3);
    CHECK(assigned.shares_storage_with(a));

    tensor<int> moved(std::move(a));     // cheap, source becomes empty
    CHECK_EQ(moved.at({1, 1}), 4);
    CHECK_EQ(a.size(), std::size_t{0});
    CHECK_THROWS(a.request_read(), std::logic_error);
}

static void autograd_flags() {
    tensor<float> plain({1.f, 2.f});
    CHECK(!plain.requires_grad());
    CHECK(plain.is_leaf());
    CHECK(!plain.grad().has_value());

    tensor<float> w({1.f, 2.f}, autograd::requires_grad);
    CHECK(w.requires_grad());
    CHECK(w.is_leaf());
    CHECK(!w.grad().has_value());       // nothing accumulated yet
    w.zero_grad();                      // harmless

    auto zw = tensor<float>::zeros({2, 2}, autograd::requires_grad);
    CHECK(zw.requires_grad());

    // A copy is another handle on the same storage *and* graph identity; deep copy()
    // is a new tensor that is connected to the graph through a Copy node.
    tensor<float> copy(w);
    CHECK(copy.requires_grad() && copy.is_leaf());
    auto deep = w.copy();
    CHECK(deep.requires_grad() && !deep.is_leaf());
    tensor<float> moved(std::move(w));
    CHECK(moved.requires_grad());

    moved.set_requires_grad(false);
    CHECK(!moved.requires_grad());
    moved.set_requires_grad(true);
    CHECK(moved.requires_grad());

    // Views of a tracked tensor are tracked (they record a node) ...
    CHECK(moved.view().requires_grad());
    // ... unless grad mode is off.
    {
        autograd::no_grad_guard guard;
        CHECK(!moved.view().requires_grad());
    }

    CHECK_THROWS(tensor<int>({1, 2}, autograd::requires_grad), std::invalid_argument);
}

static void storage_rules() {
    auto s = cognitive::device::cpu::make_storage<double>(10);
    CHECK_EQ(s->size(), std::size_t{10});
    {
        auto r = s->request_read();
        CHECK_EQ(reinterpret_cast<std::uintptr_t>(r.data()) % 64, std::uintptr_t{0});
        auto r2 = s->request_read();     // several readers at once
        CHECK(r2.data() == r.data());
    }
    {
        auto w = s->request_write();
        w.data()[9] = 1.5;
    }
    CHECK_EQ(s->request_read().data()[9], 1.5);

    CHECK_THROWS(cognitive::device::cpu::make_storage<double>(4, 3), std::invalid_argument);
    CHECK_THROWS(cognitive::device::cpu::make_storage<double>(4, 4), std::invalid_argument);
}

static void any_element_type() {
    // No restriction on the element type: strings, user types, ...
    tensor<std::string> words({"a", "bc"});
    CHECK_EQ(words.at({1}), std::string("bc"));
    auto filled = tensor<std::string>::full({2}, "x");
    CHECK_EQ(filled.at({0}), std::string("x"));
    auto blank = tensor<std::string>::zeros({3});      // default constructed
    CHECK_EQ(blank.at({2}), std::string());
    auto cp = words.copy();
    cp.fill("changed");
    CHECK_EQ(words.at({0}), std::string("a"));
}

int main() {
    cognitive::log::set_level(spdlog::level::off);   // expected errors stay quiet
    any_element_type();
    nested_lists();
    factories();
    copy_and_move();
    autograd_flags();
    storage_rules();
    return test::exit_code();
}
