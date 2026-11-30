// Comparisons, boolean operators, all() / any().
#include <string>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::tensor;

// `requires` over dependent types: false (not a hard error) when the operation does not exist.
template<class T> concept has_all = requires(const tensor<T>& t) { t.all(); t.any(); };
template<class T> concept has_not = requires(const tensor<T>& t) { !t; };
template<class T> concept has_cmp = requires(const tensor<T>& a) { a == a; a < a; a != a; };
template<class T> concept has_and = requires(const tensor<T>& a) { a && a; a || a; };
template<class T> concept has_bit = requires(const tensor<T>& a) { a & a; a | a; a ^ a; };
template<class T, class U> concept has_mixed_eq = requires(const tensor<T>& a, const tensor<U>& b) { a == b; };

static bool same(const tensor<bool>& t, const std::vector<bool>& expected) {
    if (t.size() != expected.size()) return false;
    const auto flat = t.copy().flatten();
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (flat.at({i}) != expected[i]) return false;
    }
    return true;
}

static void comparisons() {
    tensor<int> a({{1, 5, 3}, {4, 2, 6}});
    tensor<int> b({{1, 2, 9}, {4, 8, 0}});

    CHECK(same(a == b, {true, false, false, true, false, false}));
    CHECK(same(a != b, {false, true, true, false, true, true}));
    CHECK(same(a < b,  {false, false, true, false, true, false}));
    CHECK(same(a > b,  {false, true, false, false, false, true}));
    CHECK(same(a <= b, {true, false, true, true, true, false}));
    CHECK(same(a >= b, {true, true, false, true, false, true}));
    CHECK((a == b).shape() == a.shape());
    CHECK(!(a == b).requires_grad());

    // broadcasting
    tensor<int> row({1, 2, 3});
    CHECK(same(a >= row, {true, true, true, true, true, true}));
    CHECK(same(a == row, {true, false, true, false, true, false}));
    CHECK((a < row).shape() == shape_t({2, 3}));

    // views (non-contiguous) and the same storage on both sides
    CHECK(same(a.transpose(0, 1) == a.transpose(0, 1), {true, true, true, true, true, true}));
    CHECK(same(a == a.view(), {true, true, true, true, true, true}));
    cognitive::log::set_level(spdlog::level::off);
    CHECK_THROWS(tensor<int>({1, 2}) == tensor<int>({1, 2, 3}), std::invalid_argument);
}

static void scalars() {
    tensor<int> a({1, 2, 3, 4});
    CHECK(same(a == 3, {false, false, true, false}));
    CHECK(same(3 == a, {false, false, true, false}));
    CHECK(same(a != 3, {true, true, false, true}));
    CHECK(same(a < 3, {true, true, false, false}));
    CHECK(same(3 < a, {false, false, false, true}));
    CHECK(same(a >= 3, {false, false, true, true}));
    CHECK(same(2 >= a, {true, true, false, false}));
    CHECK(same(a <= 2, {true, true, false, false}));
    CHECK(same(a > 2, {false, false, true, true}));
    // the scalar is NOT truncated to the element type
    CHECK(same(a < 2.5, {true, true, false, false}));
    CHECK(same(a > 2.5, {false, false, true, true}));
    CHECK(same(a == 2.5, {false, false, false, false}));
    // a 0-d tensor is a tensor operand
    CHECK(same(a > tensor<int>::full({}, 2), {false, false, true, true}));
}

static void logic() {
    tensor<bool> p({true, true, false, false});
    tensor<bool> q({true, false, true, false});

    CHECK(same(!p, {false, false, true, true}));
    CHECK(same(p && q, {true, false, false, false}));
    CHECK(same(p || q, {true, true, true, false}));
    CHECK(same(p & q, {true, false, false, false}));
    CHECK(same(p | q, {true, true, true, false}));
    CHECK(same(p ^ q, {false, true, true, false}));
    CHECK(same(p && true, {true, true, false, false}));
    CHECK(same(false || p, {true, true, false, false}));
    CHECK(same(p & false, {false, false, false, false}));

    // truth value of non-bool elements
    tensor<int> n({0, 1, 2, 0});
    CHECK(same(!n, {true, false, false, true}));
    CHECK(same(n && n, {false, true, true, false}));
    CHECK(same(n || tensor<int>({0, 0, 0, 1}), {false, true, true, true}));

    // combined, the usual way to write a mask
    tensor<int> x({1, 5, 8, 3});
    CHECK(same((x > 2) && (x < 8), {false, true, false, true}));
    CHECK(same(!((x > 2) && (x < 8)), {true, false, true, false}));

    // bitwise on integers keeps the element type
    tensor<int> bits({1, 2, 3, 4});
    CHECK_EQ((bits & 3).at({3}), 0);
    CHECK_EQ((bits | 8).at({0}), 9);
    CHECK_EQ((bits ^ bits).at({2}), 0);
}

static void all_any() {
    tensor<bool> t({{true, true}, {true, false}});
    CHECK(!t.all());
    CHECK(t.any());
    CHECK(same(t.all(0), {true, false}));
    CHECK(same(t.all(1), {true, false}));
    CHECK(same(t.any(0), {true, true}));
    CHECK(same(t.any(-1), {true, true}));
    CHECK(t.all(0, true).shape() == shape_t({1, 2}));
    CHECK(t.any(1, true).shape() == shape_t({2, 1}));
    CHECK(t.all(0).shape() == shape_t({2}));

    tensor<int> a({{1, 2, 3}, {4, 5, 6}});
    CHECK((a > 0).all());
    CHECK(!(a > 1).all());
    CHECK((a > 5).any());
    CHECK(!(a > 6).any());
    CHECK((a == a).all());
    CHECK(a.all());                         // truthy elements
    CHECK(!tensor<int>({0, 0}).any());
    CHECK(same((a > 3).any(1), {false, true}));
    CHECK(same((a > 3).all(0), {false, false, false}));

    // non-contiguous views take the strided path
    CHECK((a.transpose(0, 1) > 0).all());
    CHECK(!(a.transpose(0, 1) > 4).all());
    CHECK((a(cognitive::slice{}, 2) > 2).all());
    CHECK(same((a.transpose(0, 1) > 3).any(0), {false, true}));

    // empty tensors: all is true, any is false
    auto empty = tensor<bool>::zeros({0});
    CHECK(empty.all());
    CHECK(!empty.any());
    auto e2 = tensor<bool>::zeros({0, 3});
    CHECK(e2.all(0).shape() == shape_t({3}));
    CHECK(e2.all(0).all());                 // all of nothing is true
    CHECK(!e2.any(0).any());
    CHECK(tensor<bool>::zeros({2, 0}).all(1).all());

    // scalar (0-d) tensors
    CHECK(tensor<bool>::full({}, true).all());
    cognitive::log::set_level(spdlog::level::off);
    CHECK_THROWS(tensor<bool>::full({}, true).all(0), std::out_of_range);
    CHECK_THROWS(t.all(2), std::out_of_range);

    // strings have no truth value: all()/any() must not exist for them
    static_assert(!has_all<std::string>);
    static_assert(has_all<int> && has_all<bool> && has_all<double>);
}

static void duck_typing() {
    // strings compare, but have no truth value, `!` or bitwise operators
    static_assert(has_cmp<std::string>);
    static_assert(!has_not<std::string>);
    static_assert(!has_and<std::string>);
    static_assert(!has_bit<double>);
    static_assert(has_bit<int> && has_bit<bool>);
    static_assert(!has_mixed_eq<double, float>);   // two element types: convert explicitly

    tensor<std::string> s({"a", "b", "c"});
    CHECK(same(s == std::string("b"), {false, true, false}));
    CHECK(same(s < std::string("b"), {true, false, false}));
}

int main() {
    comparisons();
    scalars();
    logic();
    all_any();
    duck_typing();
    return test::exit_code();
}
