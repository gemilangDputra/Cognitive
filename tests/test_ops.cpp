// Arithmetic with broadcasting, matmul, numeric factories, duck typing.
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace props = cognitive::properties;

static void same_shape() {
    tensor<int> a({{1, 2}, {3, 4}});
    tensor<int> b({{10, 20}, {30, 40}});

    CHECK_EQ((a + b).at({1, 1}), 44);
    CHECK_EQ((b - a).at({0, 1}), 18);
    CHECK_EQ((a * b).at({1, 0}), 90);
    CHECK_EQ((b / a).at({1, 1}), 10);

    auto sum = a + b;
    CHECK(!sum.shares_storage_with(a));           // results are new tensors
    CHECK(sum.shape() == shape_t({2, 2}));

    // Operands may be views of the same storage (locked once, no deadlock).
    auto self = a + a.transpose(0, 1);
    CHECK_EQ(self.at({0, 1}), 5);
    CHECK_EQ(self.at({1, 0}), 5);

    // Const views work as operands.
    const tensor<int>& ca = a;
    CHECK_EQ((ca.view() + ca.transpose(0, 1)).at({0, 1}), 5);
}

static void scalars() {
    tensor<double> a({{1, 2}, {3, 4}});
    CHECK_EQ((a + 1).at({1, 1}), 5.0);
    CHECK_EQ((10.0 - a).at({0, 0}), 9.0);
    CHECK_EQ((a * 2).at({1, 0}), 6.0);
    CHECK_EQ((8 / a).at({1, 1}), 2.0);
    CHECK_EQ((a / 2).at({0, 1}), 1.0);
}

static void broadcasting() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<int> m({{1, 2, 3}, {4, 5, 6}});
    tensor<int> row({10, 20, 30});
    const std::vector<int> col_values{100, 200};
    auto col = tensor<int>::from_flat({2, 1}, col_values);

    auto r = m + row;                             // (2,3) + (3,)
    CHECK(r.shape() == shape_t({2, 3}));
    CHECK_EQ(r.at({1, 2}), 36);

    auto c = m + col;                             // (2,3) + (2,1)
    CHECK_EQ(c.at({1, 0}), 204);

    auto outer = col + row;                       // (2,1) + (3,) -> (2,3)
    CHECK(outer.shape() == shape_t({2, 3}));
    CHECK_EQ(outer.at({1, 2}), 230);

    auto scalar = tensor<int>::full({}, 5);       // 0-d
    CHECK_EQ((m + scalar).at({0, 0}), 6);

    CHECK_THROWS(m + tensor<int>({1, 2}), std::invalid_argument);
}

static void matmul() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<int> a({{1, 2, 3}, {4, 5, 6}});        // 2x3
    tensor<int> b({{7, 8}, {9, 10}, {11, 12}});   // 3x2

    auto c = a.matmul(b);
    CHECK(c.shape() == shape_t({2, 2}));
    CHECK_EQ(c.at({0, 0}), 58);
    CHECK_EQ(c.at({0, 1}), 64);
    CHECK_EQ(c.at({1, 0}), 139);
    CHECK_EQ(c.at({1, 1}), 154);

    auto same = cognitive::matmul(a, b);          // ::matmul and .matmul agree
    CHECK_EQ(same.at({1, 1}), 154);

    // Non-contiguous operands.
    auto at = a.transpose(0, 1).copy();           // 3x2
    auto g = a.matmul(at);                        // a @ a.T
    CHECK_EQ(g.at({0, 0}), 14);
    CHECK_EQ(a.matmul(a.transpose(0, 1)).at({1, 1}), 77);

    // Vectors.
    tensor<int> v({1, 1, 1});
    auto mv = a.matmul(v);                        // (2,3)x(3,) -> (2,)
    CHECK(mv.shape() == shape_t({2}));
    CHECK_EQ(mv.at({1}), 15);
    auto vm = v.matmul(b);                        // (3,)x(3,2) -> (2,)
    CHECK(vm.shape() == shape_t({2}));
    CHECK_EQ(vm.at({0}), 27);
    auto dot = v.matmul(v);                       // 0-d
    CHECK_EQ(dot.ndim(), std::size_t{0});
    CHECK_EQ(dot.item(), 3);

    // Batches broadcast.
    auto batch = tensor<int>::ones({4, 2, 3});
    auto bb = batch.matmul(b);                    // (4,2,3)x(3,2) -> (4,2,2)
    CHECK(bb.shape() == shape_t({4, 2, 2}));
    CHECK_EQ(bb.at({3, 1, 0}), 27);

    CHECK_THROWS(a.matmul(a), std::invalid_argument);   // 3 != 2
}

static void factories() {
    cognitive::log::set_level(spdlog::level::off);

    auto r = tensor<int>::arange(5);
    CHECK(r.shape() == shape_t({5}));
    CHECK_EQ(r.at({4}), 4);
    auto s = tensor<int>::arange(2, 10, 3);       // 2, 5, 8
    CHECK(s.shape() == shape_t({3}));
    CHECK_EQ(s.at({2}), 8);
    auto neg = tensor<int>::arange(5, 0, -2);     // 5, 3, 1
    CHECK(neg.shape() == shape_t({3}));
    CHECK_EQ(neg.at({2}), 1);
    auto f = tensor<double>::arange(0.0, 1.0, 0.25);
    CHECK(f.shape() == shape_t({4}));
    CHECK_EQ(f.at({3}), 0.75);
    CHECK_EQ(tensor<int>::arange(3, 3).size(), std::size_t{0});
    CHECK_THROWS(tensor<int>::arange(0, 5, 0), std::invalid_argument);

    auto l = tensor<double>::linspace(0.0, 1.0, 5);
    CHECK_EQ(l.at({0}), 0.0);
    CHECK_EQ(l.at({1}), 0.25);
    CHECK_EQ(l.at({4}), 1.0);
    auto open = tensor<double>::linspace(0.0, 1.0, 4, false);
    CHECK_EQ(open.at({3}), 0.75);
    CHECK_EQ(tensor<double>::linspace(3.0, 9.0, 1).at({0}), 3.0);

    auto e = tensor<double>::eye(3);
    CHECK_EQ(e.at({1, 1}), 1.0);
    CHECK_EQ(e.at({0, 2}), 0.0);
    CHECK(tensor<int>::eye(2, 3).shape() == shape_t({2, 3}));

    auto z = tensor<int>::zeros_like(tensor<int>::ones({2, 2}));
    CHECK(z.shape() == shape_t({2, 2}));
    CHECK_EQ(z.at({0, 0}), 0);
    CHECK_EQ(tensor<int>::full_like(z, 4).at({1, 1}), 4);

    // Random: shape, range, reproducibility.
    cognitive::random::seed(42);
    auto u = tensor<double>::rand({1000});
    cognitive::random::seed(42);
    auto u2 = tensor<double>::rand({1000});
    bool same = true, in_range = true;
    double mean = 0;
    for (std::size_t i = 0; i < 1000; ++i) {
        same = same && u.at({i}) == u2.at({i});
        in_range = in_range && u.at({i}) >= 0.0 && u.at({i}) < 1.0;
        mean += u.at({i}) / 1000.0;
    }
    CHECK(same);
    CHECK(in_range);
    CHECK(std::abs(mean - 0.5) < 0.06);

    auto n = tensor<double>::randn({20000});
    double m = 0, var = 0;
    for (std::size_t i = 0; i < 20000; ++i) m += n.at({i}) / 20000.0;
    for (std::size_t i = 0; i < 20000; ++i) var += (n.at({i}) - m) * (n.at({i}) - m) / 20000.0;
    CHECK(std::abs(m) < 0.05);
    CHECK(std::abs(var - 1.0) < 0.06);

    auto ri = tensor<int>::randint(3, 7, {200});
    bool ri_ok = true;
    for (std::size_t i = 0; i < 200; ++i) ri_ok = ri_ok && ri.at({i}) >= 3 && ri.at({i}) < 7;
    CHECK(ri_ok);
    CHECK_THROWS(tensor<int>::randint(5, 5, {2}), std::invalid_argument);
    CHECK_THROWS(tensor<double>::rand({2}, 1.0, 1.0), std::invalid_argument);
}

// Duck typing: an operation exists exactly when the element type supports it.
struct meters {
    double v = 0;
    friend meters operator+(meters a, meters b) { return {a.v + b.v}; }
    friend meters operator-(meters a, meters b) { return {a.v - b.v}; }
};

// A user-defined fixed-point number (thousandths): not arithmetic as far as
// <type_traits> knows, but it behaves like a real number, so it is accepted.
struct fixed3 {
    long long raw = 0;
    constexpr fixed3() = default;
    constexpr explicit fixed3(int whole) : raw(whole * 1000LL) {}
    constexpr explicit fixed3(long double x) : raw(static_cast<long long>(x * 1000)) {}
    constexpr explicit operator long double() const { return static_cast<long double>(raw) / 1000; }
    constexpr explicit operator unsigned long long() const { return static_cast<unsigned long long>(raw / 1000); }
    friend constexpr fixed3 operator+(fixed3 a, fixed3 b) { fixed3 r; r.raw = a.raw + b.raw; return r; }
    friend constexpr fixed3 operator-(fixed3 a, fixed3 b) { fixed3 r; r.raw = a.raw - b.raw; return r; }
    friend constexpr fixed3 operator-(fixed3 a) { fixed3 r; r.raw = -a.raw; return r; }
    friend constexpr fixed3 operator*(fixed3 a, fixed3 b) { fixed3 r; r.raw = a.raw * b.raw / 1000; return r; }
    friend constexpr fixed3 operator/(fixed3 a, fixed3 b) { fixed3 r; r.raw = a.raw * 1000 / b.raw; return r; }
    friend constexpr bool operator==(fixed3 a, fixed3 b) { return a.raw == b.raw; }
    friend constexpr bool operator<(fixed3 a, fixed3 b) { return a.raw < b.raw; }
};

template<class X> concept tensor_mul = requires(const X& x) { x * x; };
template<class X> concept tensor_div = requires(const X& x) { x / x; };
template<class X> concept tensor_matmul = requires(const X& x) { x.matmul(x); };

static void custom_number_type() {
    auto r = tensor<fixed3>::arange(fixed3{0}, fixed3{1.0L}, fixed3{0.25L});
    CHECK_EQ(r.size(), std::size_t{4});
    CHECK_EQ(r.at({3}).raw, 750LL);

    auto m = tensor<fixed3>::arange(fixed3{4}).reshape({2, 2});
    auto p = m.matmul(m);                           // number-like kernel, no arithmetic<T> needed
    CHECK_EQ(p.at({1, 1}).raw, 11000LL);            // [[0,1],[2,3]]^2 -> 2*1 + 3*3

    cognitive::random::seed(1);
    auto u = tensor<fixed3>::rand({50});
    for (std::size_t i = 0; i < 50; ++i) CHECK(u.at({i}).raw >= 0 && u.at({i}).raw < 1000);

    tensor<fixed3> w({fixed3{2}}, cognitive::autograd::requires_grad);   // gradients need only "fractional"
    (w * w).sum().backward();
    CHECK_EQ(w.grad()->at({0}).raw, 4000LL);
}

static void duck_typing() {
    static_assert(props::can_add<int> && props::can_mul<double>);
    static_assert(props::can_add<std::string>);
    static_assert(!props::can_mul<std::string>);
    static_assert(props::can_add<meters> && !props::can_div<meters>);
    static_assert(props::can_mul<double, int, double>);

    // "Number" and "fractional" are behaviours, not built-in type lists.
    static_assert(props::number_like<int> && props::number_like<float> && !props::number_like<std::string>);
    static_assert(props::fractional_number<double> && !props::fractional_number<int>);
    static_assert(props::whole_number<int> && !props::whole_number<double> && !props::whole_number<std::string>);
    static_assert(props::fractional_number<fixed3> && props::number_like<fixed3>);
    static_assert(!props::number_like<meters>);

    tensor<std::string> a({"x", "y"});
    tensor<std::string> b({"1", "2"});
    auto c = a + b;                               // concatenation, element-wise
    CHECK_EQ(c.at({1}), std::string("y2"));
    CHECK_EQ((a + std::string("!")).at({0}), std::string("x!"));

    tensor<meters> m({{1.0}, {2.0}});
    auto d = m + m;
    CHECK_EQ(d.at({1}).v, 4.0);
    CHECK_EQ((m - m).at({0}).v, 0.0);
    // m * m, m / m and m.matmul(m) do not compile: requires-clauses reject them.
    static_assert(!tensor_mul<tensor<meters>> && !tensor_div<tensor<meters>>);
    static_assert(!tensor_matmul<tensor<meters>> && !tensor_matmul<tensor<std::string>>);
    static_assert(tensor_matmul<tensor<int>> && tensor_mul<tensor<double>>);
}

int main() {
    same_shape();
    scalars();
    broadcasting();
    matmul();
    factories();
    custom_number_type();
    duck_typing();
    return test::exit_code();
}
