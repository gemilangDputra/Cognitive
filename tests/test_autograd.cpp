// Autograd: backward, grad, no_grad, graph lifetime, and numerical gradient checks.
#include <cmath>
#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::slice;
using cognitive::tensor;
namespace ag = cognitive::autograd;
using T = tensor<double>;

/// Deterministic, non-trivial data (no two equal values, nothing near zero).
static T data(shape_t shape, double shift = 0.37) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = 0.5 + std::sin(static_cast<double>(i) * 1.3 + shift);
    return T::from_flat(std::move(shape), v);
}

/// Compares x.grad() of `loss = f(x)` with central finite differences.
static void check_grad(const char* name, const T& base, const std::function<T(const T&)>& f) {
    T x = base.copy();
    x.set_requires_grad(true);
    T loss = f(x);
    CHECK(loss.size() == 1);
    loss.backward();
    auto g = x.grad();
    CHECK(g.has_value());
    if (!g) return;
    CHECK(g->shape() == base.shape());

    const double h = 1e-6;
    bool ok = true;
    for (std::size_t i = 0; i < base.size(); ++i) {
        auto eval = [&](double delta) {
            T p = base.copy();
            { auto w = p.request_write(); w.data()[i] += delta; }
            ag::no_grad_guard guard;
            return f(p).item();
        };
        const double numeric = (eval(h) - eval(-h)) / (2 * h);
        const double analytic = g->copy().request_read().data()[i];
        if (std::abs(numeric - analytic) > 1e-5 * (1 + std::abs(numeric))) {
            ok = false;
            std::printf("  %s: element %zu analytic %.8f numeric %.8f\n", name, i, analytic, numeric);
        }
    }
    CHECK(ok);
}

static void elementwise() {
    const T w = data({2, 3}, 1.1);
    check_grad("add", data({2, 3}), [&](const T& x) { return (x + w).sum(); });
    check_grad("sub", data({2, 3}), [&](const T& x) { return ((x - w) * w).sum(); });
    check_grad("mul", data({2, 3}), [&](const T& x) { return (x * x * w).sum(); });
    check_grad("div", data({2, 3}), [&](const T& x) { return (w / (x + 3.0)).sum(); });
    check_grad("div-num", data({2, 3}), [&](const T& x) { return ((x * w) / (w + 2.0)).sum(); });
    check_grad("neg", data({2, 3}), [&](const T& x) { return ((-x) * w).sum(); });
    check_grad("scalar", data({2, 3}), [&](const T& x) { return ((2.0 * x + 1.0 - x / 4.0) * w).sum(); });
    check_grad("rscalar", data({2, 3}), [&](const T& x) { return (1.0 / (x + 3.0)).sum(); });
    // Broadcasting: gradients are summed back to the input's shape.
    check_grad("bcast-row", data({3}), [&](const T& x) { return ((w * x)).sum(); });
    check_grad("bcast-col", data({2, 1}), [&](const T& x) { return ((w - x) * (w + x)).sum(); });
    check_grad("bcast-scalar", data({}), [&](const T& x) { return (w * x).sum(); });
    check_grad("sum-dim", data({2, 3}), [&](const T& x) { return (x.sum(1) * data({2}, 2.0)).sum(); });
    check_grad("sum-dim0-keep", data({2, 3}), [&](const T& x) { return (x.sum(0, true) * data({1, 3}, 2.0)).sum(); });
}

static void matmuls() {
    check_grad("mm-a", data({2, 3}), [](const T& x) { return x.matmul(data({3, 4}, 0.9)).sum(); });
    check_grad("mm-b", data({3, 4}), [](const T& x) { return (data({2, 3}, 0.2).matmul(x) * data({2, 4}, 1.7)).sum(); });
    check_grad("mv", data({2, 3}), [](const T& x) { return (x.matmul(data({3}, 0.6)) * data({2}, 1.5)).sum(); });
    check_grad("vm", data({3}), [](const T& x) { return (x.matmul(data({3, 2}, 0.3)) * data({2}, 1.5)).sum(); });
    check_grad("dot", data({3}), [](const T& x) { return x.matmul(data({3}, 0.8)); });
    check_grad("dot-b", data({3}), [](const T& x) { return data({3}, 0.1).matmul(x * x); });
    check_grad("batch-a", data({2, 2, 3}), [](const T& x) { return (x.matmul(data({3, 2}, 0.5)) * data({2, 2, 2}, 1.1)).sum(); });
    check_grad("batch-b", data({3, 2}), [](const T& x) { return (data({2, 2, 3}, 0.4).matmul(x) * data({2, 2, 2}, 1.1)).sum(); });
    check_grad("batch-both", data({2, 1, 2, 3}), [](const T& x) {
        return (x.matmul(data({4, 3, 2}, 0.7)) * data({2, 4, 2, 2}, 1.9)).sum();
    });
    check_grad("transposed", data({3, 2}), [](const T& x) { return (x.transpose(0, 1).matmul(data({3, 2}, 0.3))).sum(); });
}

static void views() {
    const T w = data({3, 2}, 0.9);
    check_grad("transpose", data({2, 3}), [&](const T& x) { return (x.transpose(0, 1) * w).sum(); });
    check_grad("permute", data({2, 3, 2}), [&](const T& x) { return (x.permute({1, 2, 0}) * data({3, 2, 2}, 1.4)).sum(); });
    check_grad("reshape", data({2, 3}), [&](const T& x) { return (x.reshape({3, 2}) * w).sum(); });
    check_grad("flatten", data({2, 3}), [&](const T& x) { return (x.flatten() * data({6}, 1.2)).sum(); });
    check_grad("slice", data({4, 3}), [&](const T& x) { return (x.slice(0, 1, 3) * data({2, 3}, 1.2)).sum(); });
    check_grad("slice-step", data({5, 3}), [&](const T& x) { return (x.slice(0, slice{0, 5, 2}) * data({3, 3}, 1.2)).sum(); });
    check_grad("select", data({3, 2}), [&](const T& x) { return (x.select(0, -1) * data({2}, 1.2)).sum(); });
    check_grad("index", data({3, 4}), [&](const T& x) { return (x(slice{1}, 2) * data({2}, 1.6)).sum(); });
    check_grad("unsqueeze", data({3}), [&](const T& x) { return (x.unsqueeze(0) * data({2, 3}, 1.3)).sum(); });
    check_grad("squeeze", data({3, 1}), [&](const T& x) { return (x.squeeze() * data({3}, 1.3)).sum(); });
    check_grad("expand", data({1, 3}), [&](const T& x) { return (x.expand({4, 3}) * data({4, 3}, 1.3)).sum(); });
    check_grad("overlapping", data({4}), [&](const T& x) {   // two overlapping views of one tensor
        return (x.slice(0, 0, 3) * x.slice(0, 1, 4)).sum();
    });
    check_grad("copy", data({2, 2}), [&](const T& x) { return (x.copy() * data({2, 2}, 2.2)).sum(); });
    check_grad("const-view", data({2, 2}), [&](const T& x) {
        const T& cx = x;
        return (cx.transpose(0, 1) * data({2, 2}, 0.3)).sum();
    });
    check_grad("chain", data({2, 3}), [&](const T& x) {
        return ((x.transpose(0, 1).matmul(x) * 0.5) / (x.sum() + 4.0)).sum();
    });
}

static void api() {
    cognitive::log::set_level(spdlog::level::off);

    // A leaf accumulates across backward calls until zero_grad().
    T w({1.0, 2.0, 3.0}, ag::requires_grad);
    CHECK(w.requires_grad() && w.is_leaf() && !w.grad().has_value());
    (w * w).sum().backward();
    CHECK(w.grad()->at({1}) == 4.0);
    (w * 3.0).sum().backward();
    CHECK(w.grad()->at({1}) == 7.0);
    CHECK(w.grad()->is_read_only());                 // a window onto the gradient
    w.zero_grad();
    CHECK(!w.grad().has_value());

    // A value used twice gets the sum of its gradients.
    T x({2.0}, ag::requires_grad);
    T y = x * x + x;
    CHECK(y.grad_fn_name() == "Add" && !y.is_leaf() && y.requires_grad());
    y.backward();
    CHECK(x.grad()->item() == 5.0);

    // Graph lifetime: freed by default, kept on request.
    T a({3.0}, ag::requires_grad);
    T loss = (a * a).sum();
    loss.backward(true);
    loss.backward();
    CHECK(a.grad()->item() == 12.0);                 // 6 + 6
    CHECK_THROWS(loss.backward(), std::runtime_error);   // already freed

    // Explicit gradient for non-scalar outputs.
    T v({1.0, 2.0}, ag::requires_grad);
    T out = v * 2.0;
    CHECK_THROWS(out.backward(), std::invalid_argument);
    out.backward(T({1.0, 10.0}));
    CHECK(v.grad()->at({0}) == 2.0 && v.grad()->at({1}) == 20.0);
    T out2 = v * 2.0;
    CHECK_THROWS(out2.backward(T({1.0})), std::invalid_argument);   // wrong shape

    // Errors.
    CHECK_THROWS(T({1.0}).backward(), std::logic_error);           // no grad required
    CHECK_THROWS(tensor<int>({1}, ag::requires_grad), std::invalid_argument);
    CHECK_THROWS(out.set_requires_grad(false), std::logic_error);  // not a leaf

    // detach cuts the graph and shares memory.
    T d = (v * 2.0).detach();
    CHECK(!d.requires_grad());
    T cut = d * v;                                                   // only v is tracked
    CHECK(cut.requires_grad());

    // Handles share the graph identity; set_requires_grad toggles a leaf.
    T h = w;
    CHECK(h.requires_grad());
    T plain({1.0});
    plain.set_requires_grad(true);
    CHECK(plain.requires_grad() && plain.is_leaf());
    plain.set_requires_grad(false);
    CHECK(!plain.requires_grad());
}

static void grad_mode() {
    T w({1.0, 2.0}, ag::requires_grad);
    CHECK(ag::is_grad_enabled());
    {
        ag::no_grad_guard guard;
        CHECK(!ag::is_grad_enabled());
        T y = w * w;
        CHECK(!y.requires_grad());                    // not recorded
        CHECK((w.view()).requires_grad() == false);   // views not recorded either
        {
            ag::enable_grad_guard again;              // nested: back on
            CHECK((w * w).requires_grad());
        }
        CHECK(!ag::is_grad_enabled());                // restored after the inner scope
    }
    CHECK(ag::is_grad_enabled());                     // restored
    CHECK((w * w).requires_grad());

    const T r = ag::no_grad([&] { return w + w; });
    CHECK(!r.requires_grad() && ag::is_grad_enabled());

    // The mode is per thread.
    bool other_thread_enabled = false;
    {
        ag::no_grad_guard guard;
        std::thread t([&] { other_thread_enabled = ag::is_grad_enabled(); });
        t.join();
    }
    CHECK(other_thread_enabled);
}

namespace {
    /// A node whose backward hands a gradient to none, or all, of its inputs.
    struct probe_node final : ag::node<double> {
        bool passes;
        explicit probe_node(bool p) : passes(p) {}
        ag::grad_list<double> apply(const tensor<double>& g) override {
            ag::grad_list<double> r(next.size());
            if (passes) for (auto& slot : r) slot = g;
            return r;
        }
        std::string_view name() const noexcept override { return "Probe"; }
    };
}

static void skipped_node_keeps_shared_gradient() {
    // root -> {silent -> middle -> leaf, leaf}; `middle` gets no gradient, `leaf` still must.
    auto leaf = std::make_shared<ag::accumulate_node<double>>();
    auto middle = std::make_shared<probe_node>(true);
    auto silent = std::make_shared<probe_node>(false);
    auto root = std::make_shared<probe_node>(true);
    middle->next = {leaf};
    silent->next = {middle};
    root->next = {leaf, silent};
    ag::run_backward<double>(root, tensor<double>({1.0}), false);
    CHECK(leaf->grad().has_value());
    if (leaf->grad()) CHECK_EQ(leaf->grad()->at({0}), 1.0);
}

static void long_graph_is_destroyed_without_recursion() {
    tensor<double> x({1.0}, ag::requires_grad);
    {
        tensor<double> y = x;
        for (int i = 0; i < 200000; ++i) y = y + x;
    }                                                                     // used to overflow the stack
    CHECK(x.requires_grad());
}

static void inplace_recorded() {
    auto leaf = [](double v) { auto t = tensor<double>::full({2}, v); t.set_requires_grad(true); return t; };
    auto two = [] { return tensor<double>::full({2}, 2.0); };
    { auto x=leaf(3); auto q=x*2.0; q*=3.0; q.sum().backward(); CHECK_EQ(q.at({0}),18); CHECK_EQ(x.grad()->at({0}),6); }
    { auto x=leaf(3); auto y=leaf(4); auto q=x*2.0; q*=y; q.sum().backward(); CHECK_EQ(x.grad()->at({0}),8); CHECK_EQ(y.grad()->at({0}),6); }
    { auto x=leaf(3); auto y=leaf(4); auto q=x*2.0; q/=y; q.sum().backward(); CHECK_EQ(x.grad()->at({0}),0.5); CHECK_EQ(y.grad()->at({0}),-0.375); }
    { auto x=leaf(3); auto y=leaf(4); auto q=x*2.0; q-=y; q.sum().backward(); CHECK_EQ(x.grad()->at({0}),2); CHECK_EQ(y.grad()->at({0}),-1); }
    { auto x=leaf(3); auto q=x*2.0; q*=q; q.sum().backward(); CHECK_EQ(x.grad()->at({0}),24); }
    { auto x=leaf(3); auto q=x*2.0; q+=q; q.sum().backward(); CHECK_EQ(x.grad()->at({0}),4); }
    { auto x=leaf(3); auto acc=two(); acc+=x*x; acc.sum().backward(); CHECK_EQ(x.grad()->at({0}),6); }
    { auto x=leaf(3); auto q=x*2.0; auto p=q*q; q+=1.0; CHECK_THROWS(p.sum().backward(), std::exception); }   // saved value changed
    { auto x=leaf(3); auto q=x*2.0; auto v=q.view(); q*=3.0; CHECK_THROWS(v.sum(), std::exception); CHECK_THROWS(v.backward(v), std::exception); }
    { auto x=leaf(3); auto q=x*2.0; auto v=q.view(); v*=3.0; CHECK_THROWS(q.sum(), std::exception); }
    { auto x=leaf(3); auto q=x*2.0; { cognitive::autograd::no_grad_guard g; q+=1.0; } CHECK_THROWS(q.sum(), std::exception); }
    { auto x=leaf(3); CHECK_THROWS(x*=2.0, std::exception); auto v=x.view(); CHECK_THROWS(v*=2.0, std::exception); CHECK_EQ(x.at({0}),3); }
    { auto x=leaf(3); auto a=two(); auto v=a.view(); CHECK_THROWS(a+=x, std::exception); }
    { auto x=leaf(3); auto q=x*2.0; CHECK_THROWS(q.exp_(), std::exception); CHECK_THROWS(q.fill(1), std::exception); CHECK_THROWS(q.pow_(two()), std::exception); }
}

int main() {
    inplace_recorded();
    elementwise();
    matmuls();
    views();
    api();
    grad_mode();
    skipped_node_keeps_shared_gradient();
    long_graph_is_destroyed_without_recursion();
    return test::exit_code();
}
