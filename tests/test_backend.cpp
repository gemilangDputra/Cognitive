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
                  be::selector<be::onednn> && be::selector<be::eigen> && be::selector<be::lapack> && !be::selector<int>);
    static_assert(be::compiled_in<be::automatic> && be::compiled_in<be::native>);
    static_assert(be::compiled_in<be::blas> == cfg::has_blas);
    static_assert(be::compiled_in<be::onednn> == cfg::has_onednn);
    static_assert(be::compiled_in<be::eigen> == cfg::has_eigen);
    static_assert(be::compiled_in<be::lapack> == cfg::has_lapack);
    CHECK(be::name<be::blas>() == "blas" && be::name<be::onednn>() == "onednn");
    CHECK(be::name<be::eigen>() == "eigen" && be::to_string(be::kind::eigen) == "eigen");
    CHECK(be::name<be::lapack>() == "lapack" && be::to_string(be::kind::lapack) == "lapack");
    CHECK(be::to_string(be::kind::native) == "native");
    CHECK(be::blas_enabled() == cfg::has_blas);
    CHECK(be::onednn_enabled() == cfg::has_onednn);
    CHECK(be::eigen_enabled() == cfg::has_eigen);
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
        const auto blas_sum = cognitive::add<be::blas>(a, a);      // run it alone: `last_used()` reports the latest call
        CHECK(be::last_used() == be::kind::blas);
        CHECK(test::same_values(blas_sum, cognitive::add<be::native>(a, a), 1e-12));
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
        const auto dnn_product = cognitive::matmul<be::onednn>(a, b);
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(dnn_product, cognitive::matmul<be::native>(a, b), 1e-5));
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
        const auto dnn_clamped = cognitive::clamp<be::onednn>(a, -0.25f, 0.5f);
        CHECK(be::last_used() == be::kind::onednn);
        CHECK(test::same_values(dnn_clamped, cognitive::clamp<be::native>(a, -0.25f, 0.5f), 1e-6));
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
        // oneDNN is off, so `automatic` falls back to Eigen (32768 elements is above `eigen_min_elements`),
        // and to the generic loop when Eigen is not compiled in
        CHECK(be::last_used() == (cfg::has_eigen ? be::kind::eigen : be::kind::native));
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

#define CHECK_EIGEN(EIGEN_EXPR, NATIVE_EXPR) CHECK(eigen_agrees([&] { return EIGEN_EXPR; }, [&] { return NATIVE_EXPR; }, tol))

template<class F, class G>
static bool eigen_agrees(F eigen_run, G native_run, double tol) {
    const auto got = eigen_run();
    const bool ran_on_eigen = be::last_used() == be::kind::eigen;
    return ran_on_eigen && test::same_values(got, native_run(), tol);
}

/// Every operation Eigen runs, named explicitly, against the generic loop.
template<class T>
static void eigen_vs_native(double tol) {
    namespace c = cognitive;
    const auto x = pattern<T>({6, 5}, 0.1), y = pattern<T>({6, 5}, 0.4);
    const auto px = c::abs(x) + T(0.5);                       // strictly positive: sqrt, log, divisors
    const auto row = pattern<T>({5}, 0.9), col = pattern<T>({6, 1}, 0.3);
    const auto two = tensor<T>::full({}, T(2));
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const tensor<T> spiky({T(-2.5), T(-0.5), T(0.5), T(1.5), T(2.5), nan, T(0), T(-1)});
    const auto zeros8 = tensor<T>::zeros({8});

    // binary: equal shapes, broadcast either way, one number either way, strided operands
    CHECK_EIGEN(c::add<be::eigen>(x, y), c::add<be::native>(x, y));
    CHECK_EIGEN(c::subtract<be::eigen>(x, y), c::subtract<be::native>(x, y));
    CHECK_EIGEN(c::multiply<be::eigen>(x, y), c::multiply<be::native>(x, y));
    CHECK_EIGEN(c::divide<be::eigen>(x, px), c::divide<be::native>(x, px));
    CHECK_EIGEN(c::maximum<be::eigen>(x, y), c::maximum<be::native>(x, y));
    CHECK_EIGEN(c::minimum<be::eigen>(x, y), c::minimum<be::native>(x, y));
    CHECK_EIGEN(c::add<be::eigen>(x, row), c::add<be::native>(x, row));
    CHECK_EIGEN(c::multiply<be::eigen>(col, x), c::multiply<be::native>(col, x));
    CHECK_EIGEN(c::subtract<be::eigen>(col, row), c::subtract<be::native>(col, row));
    CHECK_EIGEN(c::divide<be::eigen>(two, px), c::divide<be::native>(two, px));
    CHECK_EIGEN(c::divide<be::eigen>(x, two), c::divide<be::native>(x, two));
    CHECK_EIGEN(c::add<be::eigen>(x.transpose(0, 1), y.transpose(0, 1)), c::add<be::native>(x.transpose(0, 1), y.transpose(0, 1)));
    CHECK_EIGEN(c::add<be::eigen>(two, two), c::add<be::native>(two, two));
    CHECK_EIGEN(c::maximum<be::eigen>(spiky, zeros8), c::maximum<be::native>(spiky, zeros8));   // NaN propagates
    CHECK_EIGEN(c::minimum<be::eigen>(zeros8, spiky), c::minimum<be::native>(zeros8, spiky));
    CHECK_EIGEN(c::pow<be::eigen>(px, y), c::pow<be::native>(px, y));
    CHECK_EIGEN(c::pow<be::eigen>(px, row), c::pow<be::native>(px, row));
    CHECK_EIGEN(c::pow<be::eigen>(px, T(2.5)), c::pow<be::native>(px, T(2.5)));
    CHECK_EIGEN(c::pow<be::eigen>(T(1.5), y), c::pow<be::native>(T(1.5), y));
    CHECK(c::add<be::eigen>(tensor<T>::zeros({0, 3}), tensor<T>::zeros({0, 3})).size() == 0);

    // unary (the rounding ones on halves, the rest on a NaN as well)
    CHECK_EIGEN(c::abs<be::eigen>(spiky), c::abs<be::native>(spiky));
    CHECK_EIGEN(c::sign<be::eigen>(spiky), c::sign<be::native>(spiky));
    CHECK_EIGEN(c::square<be::eigen>(x), c::square<be::native>(x));
    CHECK_EIGEN(c::sqrt<be::eigen>(px), c::sqrt<be::native>(px));
    CHECK_EIGEN(c::exp<be::eigen>(x), c::exp<be::native>(x));
    CHECK_EIGEN(c::ln<be::eigen>(px), c::ln<be::native>(px));
    CHECK_EIGEN(c::floor<be::eigen>(spiky), c::floor<be::native>(spiky));
    CHECK_EIGEN(c::ceil<be::eigen>(spiky), c::ceil<be::native>(spiky));
    CHECK_EIGEN(c::round<be::eigen>(spiky), c::round<be::native>(spiky));           // half to even
    CHECK_EIGEN(c::abs<be::eigen>(x.transpose(0, 1)), c::abs<be::native>(x.transpose(0, 1)));
    CHECK_EIGEN(c::clamp<be::eigen>(spiky, T(-1), T(1)), c::clamp<be::native>(spiky, T(-1), T(1)));
    CHECK_EIGEN(c::clamp<be::eigen>(spiky, T(1), T(-1)), c::clamp<be::native>(spiky, T(1), T(-1)));   // lo > hi gives hi
    CHECK_EIGEN(c::clamp_min<be::eigen>(spiky, T(-1)), c::clamp_min<be::native>(spiky, T(-1)));
    CHECK_EIGEN(c::clamp_max<be::eigen>(spiky, T(1)), c::clamp_max<be::native>(spiky, T(1)));
    CHECK(c::abs<be::eigen>(tensor<T>::zeros({0, 3})).size() == 0);

    // matmul and dot: 2-d, batches (also broadcast), vectors, strided and expanded operands
    const auto a = pattern<T>({6, 5}, 0.1), b = pattern<T>({5, 4}, 0.2);
    CHECK_EIGEN(c::matmul<be::eigen>(a, b), c::matmul<be::native>(a, b));
    const auto batch = pattern<T>({2, 3, 6, 5}, 0.5), bb = pattern<T>({3, 5, 4}, 0.6);
    CHECK_EIGEN(c::matmul<be::eigen>(batch, bb), c::matmul<be::native>(batch, bb));
    CHECK_EIGEN(c::matmul<be::eigen>(batch, b), c::matmul<be::native>(batch, b));
    const auto v = pattern<T>({5}, 0.3), w = pattern<T>({6}, 0.4);
    CHECK_EIGEN(c::matmul<be::eigen>(a, v), c::matmul<be::native>(a, v));
    CHECK_EIGEN(c::matmul<be::eigen>(w, a), c::matmul<be::native>(w, a));
    CHECK_EIGEN(c::dot<be::eigen>(v, v), c::dot<be::native>(v, v));
    CHECK_EIGEN(c::matmul<be::eigen>(a.transpose(0, 1), pattern<T>({6, 4}, 0.7)), c::matmul<be::native>(a.transpose(0, 1), pattern<T>({6, 4}, 0.7)));
    const auto stretched = pattern<T>({5, 1}, 0.2).expand({5, 4});    // stride 0: no BLAS layout, fine for Eigen
    CHECK_EIGEN(c::matmul<be::eigen>(a, stretched), c::matmul<be::native>(a, stretched));
}

static void eigen_backend() {
    auto base = cognitive::abs(pattern<double>({6, 5}, 0.1)) + 0.5;     // positive: no NaN in the comparison
    auto e = pattern<double>({6, 5}, 0.4);
    auto row = pattern<double>({5}, 0.9);
    tensor<double> d0 = tensor<double>::full({}, 1.7), d1 = tensor<double>::full({}, 0.3);
    if constexpr (cfg::has_eigen) {
        const auto same = [](const auto& got, const auto& want) { return test::same_values(got, want, 1e-12); };
        // equal shapes, one number each way, broadcast either way, strided input, two numbers
        const auto eigen_pow = cognitive::pow<be::eigen>(base, e);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(eigen_pow, cognitive::pow<be::native>(base, e)));
        CHECK(same(cognitive::pow<be::eigen>(base, 2.5), cognitive::pow<be::native>(base, 2.5)));
        CHECK(same(cognitive::pow<be::eigen>(base, 0.0), cognitive::pow<be::native>(base, 0.0)));
        CHECK(same(cognitive::pow<be::eigen>(1.5, e), cognitive::pow<be::native>(1.5, e)));
        CHECK(same(cognitive::pow<be::eigen>(base, row), cognitive::pow<be::native>(base, row)));
        CHECK(same(cognitive::pow<be::eigen>(cognitive::abs(row) + 0.5, e), cognitive::pow<be::native>(cognitive::abs(row) + 0.5, e)));
        CHECK(same(cognitive::pow<be::eigen>(base, e.sum(1, true)), cognitive::pow<be::native>(base, e.sum(1, true))));   // 6x1 column
        CHECK(same(cognitive::pow<be::eigen>(base.transpose(0, 1), e.transpose(0, 1)), cognitive::pow<be::native>(base.transpose(0, 1), e.transpose(0, 1))));
        CHECK(same(cognitive::pow<be::eigen>(d0, d1), cognitive::pow<be::native>(d0, d1)));
        CHECK(same(base.pow(e), cognitive::pow<be::native>(base, e)));
        // an empty result is fine
        CHECK(cognitive::pow<be::eigen>(tensor<double>::zeros({0, 3}), 2.0).size() == 0);
        // float
        auto bf = cognitive::abs(pattern<float>({6, 5}, 0.1)) + 0.5f, ef = pattern<float>({6, 5}, 0.4);
        const auto float_eigen = cognitive::pow<be::eigen>(bf, ef);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(test::same_values(float_eigen, cognitive::pow<be::native>(bf, ef), 1e-5));
        // everything Eigen runs, in both element types
        eigen_vs_native<double>(1e-12);
        eigen_vs_native<float>(1e-5);
        // errors: an element type Eigen does not take, an operation it has no kernel for, an empty product
        tensor<long double> ld({1.0L, 2.0L});
        CHECK_THROWS(cognitive::pow<be::eigen>(ld, ld), std::invalid_argument);
        CHECK_THROWS(cognitive::add<be::eigen>(ld, ld), std::invalid_argument);
        CHECK_THROWS(cognitive::abs<be::eigen>(ld), std::invalid_argument);
        CHECK_THROWS(cognitive::matmul<be::eigen>(ld, ld), std::invalid_argument);
        CHECK_VALUES(cognitive::pow(ld, ld), {1, 4});                         // `automatic` falls back to native
        CHECK_VALUES(cognitive::add(ld, ld), {2, 4});
        CHECK_THROWS(cognitive::trunc<be::eigen>(base), std::invalid_argument);
        CHECK(test::same_values(cognitive::trunc(base), cognitive::trunc<be::native>(base)));
        CHECK_THROWS(cognitive::matmul<be::eigen>(tensor<double>::zeros({3, 0}), tensor<double>::zeros({0, 2})), std::invalid_argument);
        CHECK(test::same_values(cognitive::matmul(tensor<double>::zeros({3, 0}), tensor<double>::zeros({0, 2})),
                                cognitive::matmul<be::native>(tensor<double>::zeros({3, 0}), tensor<double>::zeros({0, 2}))));

        // `automatic` takes Eigen for large float / double tensors only, and still agrees with native
        auto big = cognitive::abs(pattern<double>({256, 128}, 0.1)) + 0.5, big_e = pattern<double>({256, 128}, 0.4);
        auto auto_out = cognitive::pow(big, big_e);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(auto_out, cognitive::pow<be::native>(big, big_e)));
        (void)cognitive::pow(base, e);                                         // 30 elements: below the threshold
        CHECK(be::last_used() == be::kind::native);
        be::enable_eigen(false);
        (void)cognitive::pow(big, big_e);
        CHECK(be::last_used() == be::kind::native);
        CHECK(same(cognitive::pow<be::eigen>(big, big_e), auto_out));         // an explicit backend ignores the switch
        be::enable_eigen(true);

        // the other operations follow the same rule: large packed operands only, never a hidden copy
        auto sum_big = cognitive::add(big, big_e);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(sum_big, cognitive::add<be::native>(big, big_e)));
        const auto row128 = pattern<double>({128}, 0.9);
        (void)cognitive::add(big, row128);                                     // broadcast operand: stays native
        CHECK(be::last_used() == be::kind::native);
        (void)cognitive::exp(big);
        CHECK(be::last_used() == be::kind::eigen);
        (void)cognitive::abs(base);                                            // 30 elements
        CHECK(be::last_used() == be::kind::native);
        (void)cognitive::clamp(big, -0.5, 0.5);
        CHECK(be::last_used() == be::kind::eigen);
        const auto a_small = [&] { return pattern<double>({4, 4}, 0.1); };
        const auto b_small = [&] { return pattern<double>({4, 4}, 0.2); };
        auto m1 = pattern<double>({128, 128}, 0.1), m2 = pattern<double>({128, 128}, 0.2);
        auto prod = cognitive::matmul(m1, m2);                                 // 2M multiply-adds
        if (!cfg::has_blas && !cfg::has_onednn) CHECK(be::last_used() == be::kind::eigen);
        CHECK(test::same_values(prod, cognitive::matmul<be::native>(m1, m2), 1e-9));
        (void)cognitive::matmul(a_small(), b_small());                          // tiny: native (BLAS takes any size)
        if (!cfg::has_blas) CHECK(be::last_used() == be::kind::native);
        be::enable_eigen(false);
        (void)cognitive::add(big, big_e);
        CHECK(be::last_used() == be::kind::native);
        be::enable_eigen(true);

        // in-place on a large packed target
        auto t1 = big.copy();
        t1 += big_e;
        if (!cfg::has_blas) CHECK(be::last_used() == be::kind::eigen);     // BLAS takes `+=` first (axpy)
        CHECK(same(t1, sum_big));
        auto t2 = big.copy();
        t2 *= tensor<double>::full({}, 3.0);
        if (!cfg::has_blas) CHECK(be::last_used() == be::kind::eigen);     // BLAS takes `*= number` first (scal)
        CHECK(same(t2, cognitive::multiply<be::native>(big, tensor<double>::full({}, 3.0))));
        auto t3 = big.copy();
        t3.maximum_(big_e);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(t3, cognitive::maximum<be::native>(big, big_e)));
        auto t4 = cognitive::abs<be::native>(big) + 0.5;
        t4.sqrt_();
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(t4, cognitive::sqrt<be::native>(cognitive::abs<be::native>(big) + 0.5)));
        auto t5 = big.copy();
        t5.clamp_(-0.25, 0.25);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(t5, cognitive::clamp<be::native>(big, -0.25, 0.25)));
        auto t6 = big.copy();
        t6.clamp_min_(0.0);
        CHECK(same(t6, cognitive::clamp_min<be::native>(big, 0.0)));
        auto t7 = big.copy();
        t7.trunc_();                                                           // no Eigen kernel: generic loop
        CHECK(be::last_used() == be::kind::native);
        CHECK(same(t7, cognitive::trunc<be::native>(big)));
        const auto pos_big = cognitive::abs<be::native>(big) + 0.5;
        auto t8 = pos_big.copy();
        t8.pow_(big_e);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(t8, cognitive::pow<be::native>(pos_big, big_e)));
        auto t9 = pos_big.copy();
        t9.pow_(2.5);
        CHECK(be::last_used() == be::kind::eigen);
        CHECK(same(t9, cognitive::pow<be::native>(pos_big, 2.5)));

        // gradients through the Eigen path (Eigen on the forward pass, the backward pass is generic)
        tensor<double> x({1.0, 2.0}, cognitive::autograd::requires_grad);
        cognitive::pow<be::eigen>(x, 3.0).sum().backward();
        CHECK(test::same_values(*x.grad(), {3, 12}));
        tensor<double> w({1.0, 1.5, 2.0, 0.5, 1.0}, cognitive::autograd::requires_grad);
        cognitive::pow<be::eigen>(base, w).sum().backward();      // base 6x5, exponent 5: grad summed back to 5
        CHECK(w.grad()->shape() == w.shape());
    } else {
        CHECK_THROWS(cognitive::pow<be::eigen>(base, e), std::logic_error);
        CHECK_THROWS(cognitive::matmul<be::eigen>(base, pattern<double>({5, 4}, 0.2)), std::logic_error);
        CHECK_THROWS(cognitive::add<be::eigen>(base, base), std::logic_error);
        CHECK_THROWS(cognitive::abs<be::eigen>(base), std::logic_error);
        CHECK_THROWS(cognitive::maximum<be::eigen>(base, base), std::logic_error);
        CHECK_THROWS(cognitive::clamp<be::eigen>(base, -0.5, 0.5), std::logic_error);
        // `automatic` never needs Eigen
        CHECK(test::same_values(cognitive::pow(base, e), cognitive::pow<be::native>(base, e), 1e-12));
        CHECK(be::last_used() == be::kind::native);
    }
}

/// LAPACK only has solve / inv / det / svd (tests/test_linalg.cpp): every other operation refuses it.
static void lapack_is_linalg_only() {
    auto a = pattern<double>({6, 5}, 0.1), b = pattern<double>({5, 4}, 0.2);
    if constexpr (cfg::has_lapack) {
        CHECK_THROWS(cognitive::matmul<be::lapack>(a, b), std::invalid_argument);
        CHECK_THROWS(cognitive::add<be::lapack>(a, a), std::invalid_argument);
        CHECK_THROWS(cognitive::abs<be::lapack>(a), std::invalid_argument);
        CHECK_THROWS(cognitive::pow<be::lapack>(a, a), std::invalid_argument);
    } else {
        CHECK_THROWS(cognitive::matmul<be::lapack>(a, b), std::logic_error);
        CHECK_THROWS(cognitive::add<be::lapack>(a, a), std::logic_error);
        CHECK_THROWS(cognitive::abs<be::lapack>(a), std::logic_error);
        CHECK_THROWS(cognitive::pow<be::lapack>(a, a), std::logic_error);
    }
    CHECK(be::lapack_enabled() == cfg::has_lapack);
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
    std::printf("backends compiled in: blas=%s onednn=%s eigen=%s\n", cfg::has_blas ? "yes" : "no",
                cfg::has_onednn ? "yes" : "no", cfg::has_eigen ? "yes" : "no");
    tags();
    defaults_and_native();
    blas_backend();
    onednn_backend();
    eigen_backend();
    lapack_is_linalg_only();
    autograd_through_backends();
    CHECK(be::blas_enabled() == cfg::has_blas && be::onednn_enabled() == cfg::has_onednn);
    CHECK(be::eigen_enabled() == cfg::has_eigen);
    return test::exit_code();
}
