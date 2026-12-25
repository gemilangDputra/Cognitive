// matmul: native kernel always; BLAS path (when compiled in) must agree with it.
#include <cmath>
#include <cstddef>
#include <vector>

#include <cognitive/kernel/blas/blas.hpp>
#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::slice;
using cognitive::tensor;
namespace be = cognitive::backend;

static void describe() {
    using be::describe_operand;
    // Plain row-major 3 x 4 (strides 4, 1): as stored, ld = 4.
    auto plain = describe_operand(3, 4, 4, 1);
    CHECK(plain && !plain->transposed && plain->ld == 4);
    // Its transpose (4 x 3, strides 1, 4): column-major view, ld = 4.
    auto transposed = describe_operand(4, 3, 1, 4);
    CHECK(transposed && transposed->transposed && transposed->ld == 4);
    // A column slice of a wider matrix keeps the wider leading dimension.
    auto sliced = describe_operand(3, 2, 8, 1);
    CHECK(sliced && !sliced->transposed && sliced->ld == 8);
    // Row vector from a promoted 1-d operand (stride 0 on the added row).
    auto row = describe_operand(1, 5, 0, 1);
    CHECK(row && !row->transposed && row->ld == 5);
    // Strided vector: usable as a column-major matrix.
    auto strided = describe_operand(1, 5, 0, 3);
    CHECK(strided && strided->transposed && strided->ld == 3);
    // Stride 0 broadcast and interleaved layouts are not BLAS-compatible.
    CHECK(!describe_operand(3, 4, 0, 1));
    CHECK(!describe_operand(3, 4, 8, 2));
    CHECK(!describe_operand(3, 4, 2, 3));
    // Overlapping rows (ld < cols) are rejected.
    CHECK(!describe_operand(3, 4, 2, 1));
}

template<typename T>
static tensor<T> pattern(shape_t shape, double shift) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<T>(std::sin(static_cast<double>(i) * 0.7 + shift));
    return tensor<T>::from_flat(std::move(shape), v);
}

template<typename T>
static double max_diff(const tensor<T>& x, const tensor<T>& y) {
    CHECK(x.shape() == y.shape());
    const auto a = x.copy(), b = y.copy();
    const auto pa = a.request_read(), pb = b.request_read();
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(double(pa.data()[i]) - double(pb.data()[i])));
    return worst;
}

/// Same product with BLAS on and off must agree.
template<typename T>
static void agree(const char* name, const tensor<T>& a, const tensor<T>& b, double tol) {
    be::enable_blas(true);
    auto accelerated = a.matmul(b);
    be::enable_blas(false);
    auto native = a.matmul(b);
    be::enable_blas(true);
    const double diff = max_diff(accelerated, native);
    if (diff > tol) std::printf("  %s: BLAS and native differ by %g\n", name, diff);
    CHECK(diff <= tol);
}

template<typename T>
static void layouts(double tol) {
    auto a = pattern<T>({5, 7}, 0.1);
    auto b = pattern<T>({7, 4}, 0.9);
    agree("plain", a, b, tol);
    agree("a^T", pattern<T>({7, 5}, 0.2).transpose(0, 1), b, tol);
    agree("b^T", a, pattern<T>({4, 7}, 0.3).transpose(0, 1), tol);
    agree("both^T", pattern<T>({7, 5}, 0.2).transpose(0, 1), pattern<T>({4, 7}, 0.3).transpose(0, 1), tol);
    agree("col-slice", pattern<T>({5, 9}, 0.4).slice(1, slice{1, 8}), b, tol);          // ld 9
    agree("row-slice", pattern<T>({9, 7}, 0.5).slice(0, slice{2, 7}), b, tol);
    agree("strided-rows", pattern<T>({10, 7}, 0.5).slice(0, slice{0, 10, 2}), b, tol);   // rs 14
    agree("vec", a, pattern<T>({7}, 0.6), tol);
    agree("vec-left", pattern<T>({7}, 0.6), b, tol);
    agree("dot", pattern<T>({7}, 0.6), pattern<T>({7}, 0.1), tol);
    agree("batch", pattern<T>({3, 5, 7}, 0.7), b, tol);
    agree("batch-both", pattern<T>({3, 1, 5, 7}, 0.7), pattern<T>({2, 7, 4}, 0.8), tol);
    agree("interleaved", pattern<T>({5, 14}, 0.4).slice(1, slice{0, 14, 2}), b, tol);  // cs 2: native only
    agree("broadcast-b", a, pattern<T>({7, 1}, 0.2).expand({7, 4}), tol);              // stride 0: native only
    agree("k=1", pattern<T>({5, 1}, 0.1), pattern<T>({1, 4}, 0.2), tol);
    agree("m=1", pattern<T>({1, 7}, 0.1), b, tol);
    agree("empty-k", pattern<T>({5, 0}, 0.1), pattern<T>({0, 4}, 0.2), tol);
}

static void exact_values() {
    // Native and BLAS must both give the textbook answer (integers in double).
    tensor<double> a({{1, 2, 3}, {4, 5, 6}});
    tensor<double> b({{7, 8}, {9, 10}, {11, 12}});
    for (bool on : {true, false}) {
        be::enable_blas(on);
        auto c = a.matmul(b);
        CHECK(c.at({0, 0}) == 58 && c.at({0, 1}) == 64 && c.at({1, 0}) == 139 && c.at({1, 1}) == 154);
        auto t = a.transpose(0, 1).matmul(a);           // (3,2)x(2,3)
        CHECK(t.at({2, 2}) == 45 && t.at({0, 1}) == 22);
    }
    be::enable_blas(true);
}

int main() {
    cognitive::log::set_level(spdlog::level::off);
    std::printf("BLAS compiled in: %s\n", cognitive::config::has_blas ? "yes" : "no (native only)");
    describe();
    exact_values();
    layouts<double>(1e-12);
    layouts<float>(1e-5);
    CHECK(be::blas_enabled() == cognitive::config::has_blas);   // the switch is back on
    return test::exit_code();
}
