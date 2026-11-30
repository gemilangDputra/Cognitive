// Backend selection: matmul<backend::blas>, add<backend::onednn>, ... and the `automatic` default.
#include <cstdio>
#include <stdexcept>

#include "tensor_util.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace be = cognitive::backend;
namespace cfg = cognitive::config;

template<typename T>
static tensor<T> pattern(shape_t shape, double shift) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<T>(std::sin(static_cast<double>(i) * 0.7 + shift));
    return tensor<T>::from_flat(std::move(shape), v);
}

static void tags() {
    static_assert(be::selector<be::automatic> && be::selector<be::native> && be::selector<be::blas> &&
                  be::selector<be::onednn> && !be::selector<int>);
    static_assert(be::compiled_in<be::automatic> && be::compiled_in<be::native>);
    static_assert(be::compiled_in<be::blas> == cfg::has_blas);
    static_assert(be::compiled_in<be::onednn> == cfg::has_onednn);
    CHECK(be::name<be::blas>() == "blas" && be::name<be::onednn>() == "onednn");
    CHECK(be::to_string(be::kind::native) == "native");
    CHECK(be::blas_enabled() == cfg::has_blas);
    CHECK(be::onednn_enabled() == cfg::has_onednn);
}

static void defaults_and_native() {
    auto a = pattern<double>({6, 5}, 0.1), b = pattern<double>({5, 4}, 0.2);
    auto reference = cognitive::matmul<be::native>(a, b);
    CHECK(be::last_used() == be::kind::native);
    CHECK(test::same_values(a.matmul(b), reference, 1e-12));
    CHECK(test::same_values(cognitive::matmul(a, b), reference, 1e-12));
    CHECK(test::same_values(cognitive::matmul<be::automatic>(a, b), reference, 1e-12));
    CHECK(test::same_values(a.matmul<be::native>(b), reference, 1e-12));
    CHECK(test::same_values(cognitive::dot<be::native>(a, b), reference, 1e-12));

    // The run-time switches steer `automatic` only.
    be::enable_blas(false);
    be::enable_onednn(false);
    (void)cognitive::matmul(a, b);
    CHECK(be::last_used() == be::kind::native);
    be::enable_blas(true);
    be::enable_onednn(true);

    // Any element type still works on the default and on `native`.
    tensor<int> i({{1, 2}, {3, 4}});
    CHECK(test::same_values(cognitive::matmul(i, i), {7, 10, 15, 22}));
    CHECK(test::same_values(cognitive::matmul<be::native>(i, i), {7, 10, 15, 22}));
    CHECK(test::same_values(cognitive::maximum<be::native>(i, i.transpose(0, 1)), {1, 3, 3, 4}));
    CHECK(test::same_values(cognitive::abs<be::native>(tensor<int>({-1, 2})), {1, 2}));
    CHECK(test::same_values(cognitive::add<be::native>(i, i), {2, 4, 6, 8}));
    CHECK(test::same_values(cognitive::clamp<be::native>(i, 2, 3), {2, 2, 3, 3}));
}

static void blas_backend() {
    auto a = pattern<double>({6, 5}, 0.1), b = pattern<double>({5, 4}, 0.2);
    tensor<int> i({{1, 2}, {3, 4}});
    if constexpr (cfg::has_blas) {
        const auto reference = cognitive::matmul<be::native>(a, b);
        // gemm
        CHECK(test::same_values(cognitive::matmul<be::blas>(a, b), reference, 1e-12));
        CHECK(be::last_used() == be::kind::blas);
        // gemv (matrix . vector, vector . matrix) and dot
        auto v = pattern<double>({5}, 0.3), w = pattern<double>({6}, 0.4);
        CHECK(test::same_values(cognitive::matmul<be::blas>(a, v), cognitive::matmul<be::native>(a, v), 1e-12));
        CHECK(test::same_values(cognitive::matmul<be::blas>(w, a), cognitive::matmul<be::native>(w, a), 1e-12));
        CHECK(test::same_values(cognitive::dot<be::blas>(v, v), cognitive::dot<be::native>(v, v), 1e-12));
        CHECK(test::same_values(cognitive::matmul<be::blas>(a.transpose(0, 1), a), cognitive::matmul<be::native>(a.transpose(0, 1), a), 1e-12));
        CHECK(test::same_values(cognitive::matmul<be::blas>(a.transpose(0, 1), w), cognitive::matmul<be::native>(a.transpose(0, 1), w), 1e-12));
        // a batch times one shared matrix merges into one gemm
        auto batch = pattern<double>({3, 6, 5}, 0.5);
        CHECK(test::same_values(cognitive::matmul<be::blas>(batch, b), cognitive::matmul<be::native>(batch, b), 1e-12));
        // float
        auto af = pattern<float>({6, 5}, 0.1), bf = pattern<float>({5, 4}, 0.2);
        CHECK(test::same_values(cognitive::matmul<be::blas>(af, bf), cognitive::matmul<be::native>(af, bf), 1e-5));
        // errors: wrong element type, a layout BLAS cannot address
        CHECK_THROWS(cognitive::matmul<be::blas>(i, i), std::invalid_argument);
        CHECK_THROWS(cognitive::matmul<be::blas>(a, pattern<double>({5, 1}, 0.2).expand({5, 4})), std::invalid_argument);
        // there is no element-wise BLAS routine, except add / subtract of equal shapes
        CHECK(test::same_values(cognitive::add<be::blas>(a, a), cognitive::add<be::native>(a, a), 1e-12));
        CHECK(be::last_used() == be::kind::blas);
        CHECK(test::same_values(cognitive::subtract<be::blas>(a, a.copy()), cognitive::subtract<be::native>(a, a), 1e-12));
        CHECK_THROWS(cognitive::multiply<be::blas>(a, a), std::invalid_argument);
        CHECK_THROWS(cognitive::add<be::blas>(a, pattern<double>({5}, 0.1)), std::invalid_argument);
        CHECK_THROWS(cognitive::maximum<be::blas>(a, a), std::invalid_argument);
        CHECK_THROWS(cognitive::abs<be::blas>(a), std::invalid_argument);
        // in-place: axpy / scal
        auto x = a.copy();
        x += a;
        CHECK(be::last_used() == be::kind::blas);
        CHECK(test::same_values(x, cognitive::add<be::native>(a, a), 1e-12));
        x *= 0.5;
        CHECK(be::last_used() == be::kind::blas);
        CHECK(test::same_values(x, a, 1e-12));
        x.neg_();
        CHECK(be::last_used() == be::kind::blas);
        CHECK(test::same_values(x, cognitive::multiply<be::native>(a, tensor<double>::full({}, -1.0)), 1e-12));
        be::enable_blas(false);
        x += a;
        CHECK(be::last_used() == be::kind::native);
        be::enable_blas(true);
    } else {
        CHECK_THROWS(cognitive::matmul<be::blas>(a, b), std::logic_error);
        CHECK_THROWS(cognitive::dot<be::blas>(a, b), std::logic_error);
        CHECK_THROWS(cognitive::add<be::blas>(a, a), std::logic_error);
        CHECK_THROWS(cognitive::abs<be::blas>(a), std::logic_error);
    }
}

static void onednn_backend() {
    auto a = pattern<float>({6, 5}, 0.1), b = pattern<float>({5, 4}, 0.2);
    tensor<double> d({{1.0, 2.0}, {3.0, 4.0}});
    if constexpr (cfg::has_onednn) {
        CHECK(test::same_values(cognitive::matmul<be::onednn>(a, b), cognitive::matmul<be::native>(a, b), 1e-5));
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(cognitive::matmul<be::onednn>(a.transpose(0, 1), a), cognitive::matmul<be::native>(a.transpose(0, 1), a), 1e-5));
        auto batch = pattern<float>({3, 6, 5}, 0.5);
        CHECK(test::same_values(cognitive::matmul<be::onednn>(batch, b), cognitive::matmul<be::native>(batch, b), 1e-5));
        auto v = pattern<float>({5}, 0.3);
        CHECK(test::same_values(cognitive::matmul<be::onednn>(a, v), cognitive::matmul<be::native>(a, v), 1e-5));

        // binary: same shape, broadcast on the second operand, broadcast on the first (commutative swap / not)
        auto row = pattern<float>({5}, 0.9);
        CHECK(test::same_values(cognitive::add<be::onednn>(a, a), cognitive::add<be::native>(a, a), 1e-6));
        CHECK(test::same_values(cognitive::add<be::onednn>(a, row), cognitive::add<be::native>(a, row), 1e-6));
        CHECK(test::same_values(cognitive::add<be::onednn>(row, a), cognitive::add<be::native>(row, a), 1e-6));
        CHECK(test::same_values(cognitive::multiply<be::onednn>(row, a), cognitive::multiply<be::native>(row, a), 1e-6));
        CHECK(test::same_values(cognitive::subtract<be::onednn>(a, row), cognitive::subtract<be::native>(a, row), 1e-6));
        CHECK(test::same_values(cognitive::divide<be::onednn>(a, row + 3.0f), cognitive::divide<be::native>(a, row + 3.0f), 1e-5));
        CHECK(test::same_values(cognitive::maximum<be::onednn>(a, row), cognitive::maximum<be::native>(a, row), 1e-6));
        CHECK(test::same_values(cognitive::minimum<be::onednn>(a, a.transpose(0, 1).copy().reshape({6, 5})), cognitive::minimum<be::native>(a, a.transpose(0, 1).copy().reshape({6, 5})), 1e-6));
        // a non-packed operand is copied into packed form first
        CHECK(test::same_values(cognitive::add<be::onednn>(a.transpose(0, 1), a.transpose(0, 1)), cognitive::add<be::native>(a.transpose(0, 1), a.transpose(0, 1)), 1e-6));
        // eltwise
        CHECK(test::same_values(cognitive::abs<be::onednn>(a), cognitive::abs<be::native>(a), 1e-6));
        CHECK(test::same_values(cognitive::square<be::onednn>(a), cognitive::square<be::native>(a), 1e-6));
        CHECK(test::same_values(cognitive::sqrt<be::onednn>(cognitive::abs(a)), cognitive::sqrt<be::native>(cognitive::abs(a)), 1e-5));
        CHECK(test::same_values(cognitive::exp<be::onednn>(a), cognitive::exp<be::native>(a), 1e-5));
        CHECK(test::same_values(cognitive::ln<be::onednn>(cognitive::abs(a) + 1.0f), cognitive::ln<be::native>(cognitive::abs(a) + 1.0f), 1e-5));
        CHECK(test::same_values(cognitive::clamp<be::onednn>(a, -0.25f, 0.5f), cognitive::clamp<be::native>(a, -0.25f, 0.5f), 1e-6));
        CHECK(be::last_used() == be::kind::onednn);
        // errors: wrong element type, an operation with no primitive
        CHECK_THROWS(cognitive::matmul<be::onednn>(d, d), std::invalid_argument);
        CHECK_THROWS(cognitive::add<be::onednn>(d, d), std::invalid_argument);
        CHECK_THROWS(cognitive::abs<be::onednn>(d), std::invalid_argument);

        // `automatic` takes oneDNN for large packed float work and still agrees with native
        auto big = pattern<float>({256, 128}, 0.1);
        auto big2 = pattern<float>({256, 128}, 0.4);
        auto sum_auto = big + big2;
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(sum_auto, cognitive::add<be::native>(big, big2), 1e-6));
        (void)cognitive::abs(big);
        CHECK(be::last_used() == be::kind::onednn);
        be::enable_onednn(false);
        (void)(big + big2);
        CHECK(be::last_used() == be::kind::native);
        be::enable_onednn(true);
        // in place
        auto x = big.copy();
        x.maximum_(big2);
        CHECK(be::last_used() == be::kind::onednn || be::last_used() == be::kind::blas || be::last_used() == be::kind::native);
        CHECK(test::same_values(x, cognitive::maximum<be::native>(big, big2), 1e-6));
        auto y = big.copy();
        y.clamp_(-0.5f, 0.5f);
        CHECK(test::same_values(y, cognitive::clamp<be::native>(big, -0.5f, 0.5f), 1e-6));
        auto z = big.copy();
        z.abs_();
        CHECK(test::same_values(z, cognitive::abs<be::native>(big), 1e-6));
    } else {
        CHECK_THROWS(cognitive::matmul<be::onednn>(a, b), std::logic_error);
        CHECK_THROWS(cognitive::add<be::onednn>(a, a), std::logic_error);
        CHECK_THROWS(cognitive::abs<be::onednn>(a), std::logic_error);
        CHECK_THROWS(cognitive::maximum<be::onednn>(a, a), std::logic_error);
    }
}

static void autograd_through_backends() {
    // The explicit-backend forms record the graph like the operators do.
    tensor<double> x({1.0, 2.0}, cognitive::autograd::requires_grad);
    cognitive::multiply<be::native>(x, x).sum().backward();
    CHECK(test::same_values(*x.grad(), {2, 4}));
    tensor<double> w({{1.0, 2.0}, {3.0, 4.0}}, cognitive::autograd::requires_grad);
    cognitive::matmul<be::native>(w, w).sum().backward();
    CHECK(test::same_values(*w.grad(), {7, 11, 9, 13}));
    if constexpr (cfg::has_blas) {
        tensor<double> w2({{1.0, 2.0}, {3.0, 4.0}}, cognitive::autograd::requires_grad);
        cognitive::matmul<be::blas>(w2, w2).sum().backward();
        CHECK(test::same_values(*w2.grad(), {7, 11, 9, 13}));
    }
}

int main() {
    cognitive::log::set_level(spdlog::level::off);
    std::printf("backends compiled in: blas=%s onednn=%s\n", cfg::has_blas ? "yes" : "no", cfg::has_onednn ? "yes" : "no");
    tags();
    defaults_and_native();
    blas_backend();
    onednn_backend();
    autograd_through_backends();
    CHECK(be::blas_enabled() == cfg::has_blas && be::onednn_enabled() == cfg::has_onednn);
    return test::exit_code();
}
