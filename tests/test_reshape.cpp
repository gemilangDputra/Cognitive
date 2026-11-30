// reshape / flatten / permute / squeeze / unsqueeze: views only, never a copy.
#include <cstddef>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::slice;
using cognitive::tensor;

static tensor<int> iota(shape_t shape) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<int> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<int>(i);
    return tensor<int>::from_flat(std::move(shape), v);
}

static void reshape_contiguous() {
    cognitive::log::set_level(spdlog::level::off);
    auto a = iota({2, 3, 4});

    auto r = a.reshape({6, 4});
    CHECK(r.shape() == shape_t({6, 4}));
    CHECK(r.shares_storage_with(a));              // a view, no copy
    CHECK_EQ(r.at({5, 3}), 23);

    auto inferred = a.reshape({-1, 4});
    CHECK(inferred.shape() == shape_t({6, 4}));
    CHECK(a.reshape({2, -1}).shape() == shape_t({2, 12}));
    CHECK(a.reshape({24}).shape() == shape_t({24}));

    r.fill(9);                                    // writes show through
    CHECK_EQ(a.at({1, 2, 3}), 9);

    CHECK_THROWS(a.reshape({5, 5}), std::invalid_argument);       // wrong count
    CHECK_THROWS(a.reshape({-1, -1}), std::invalid_argument);     // two inferred
    CHECK_THROWS(a.reshape({-2, 12}), std::invalid_argument);     // bad size
    CHECK_THROWS(a.reshape({5, -1}), std::invalid_argument);      // 24 % 5 != 0
}

static void reshape_needs_stride_compat() {
    cognitive::log::set_level(spdlog::level::off);
    auto a = iota({2, 3});

    // A transpose cannot always be flattened without copying ...
    CHECK_THROWS(a.transpose(0, 1).reshape({6}), std::invalid_argument);
    // ... and copy() is the documented way out.
    auto flat = a.transpose(0, 1).copy().reshape({6});
    CHECK_EQ(flat.at({1}), 3);

    // A column slice splits fine along its own dimensions.
    auto col = iota({4, 6}).slice(1, slice{0, 6, 2});             // shape (4, 3), stride (6, 2)
    CHECK(col.reshape({4, 3, 1}).shape() == shape_t({4, 3, 1}));
    CHECK(col.reshape({2, 2, 3}).shares_storage_with(col));
    CHECK(col.reshape({12}).stride() == shape_t({2}));            // uniform step 2: still a view
    auto left = iota({4, 6}).slice(1, 0, 3);                      // shape (4, 3), stride (6, 1)
    CHECK_THROWS(left.reshape({12}), std::invalid_argument);      // rows are not adjacent
}

static void flatten() {
    cognitive::log::set_level(spdlog::level::off);
    auto a = iota({2, 3, 4});
    CHECK(a.flatten().shape() == shape_t({24}));
    CHECK(a.flatten(1).shape() == shape_t({2, 12}));
    CHECK(a.flatten(0, 1).shape() == shape_t({6, 4}));
    CHECK(a.flatten(-2, -1).shape() == shape_t({2, 12}));
    CHECK_EQ(a.flatten().at({23}), 23);
    CHECK(a.flatten().shares_storage_with(a));
    CHECK_THROWS(a.flatten(2, 1), std::invalid_argument);
    CHECK_THROWS(a.flatten(0, 3), std::out_of_range);
    auto scalar = tensor<int>::full({}, 4);
    CHECK(scalar.flatten().shape() == shape_t({1}));
}

static void permute_squeeze() {
    cognitive::log::set_level(spdlog::level::off);
    auto a = iota({2, 3, 4});

    auto p = a.permute({2, 0, 1});
    CHECK(p.shape() == shape_t({4, 2, 3}));
    CHECK(p.stride() == shape_t({1, 12, 4}));
    CHECK_EQ(p.at({3, 1, 2}), a.at({1, 2, 3}));
    CHECK(a.permute({-1, 0, 1}).shape() == shape_t({4, 2, 3}));
    CHECK_THROWS(a.permute({0, 1}), std::invalid_argument);       // wrong count
    CHECK_THROWS(a.permute({0, 0, 1}), std::invalid_argument);    // repeated
    CHECK_THROWS(a.permute({0, 1, 3}), std::out_of_range);

    auto u = a.unsqueeze(0);
    CHECK(u.shape() == shape_t({1, 2, 3, 4}));
    CHECK(a.unsqueeze(-1).shape() == shape_t({2, 3, 4, 1}));
    CHECK(a.unsqueeze(2).shape() == shape_t({2, 3, 1, 4}));
    CHECK_THROWS(a.unsqueeze(4), std::out_of_range);
    CHECK_EQ(a.unsqueeze(-1).at({1, 2, 3, 0}), 23);

    auto s = iota({1, 3, 1, 4});
    CHECK(s.squeeze().shape() == shape_t({3, 4}));
    CHECK(s.squeeze(0).shape() == shape_t({3, 1, 4}));
    CHECK(s.squeeze(1).shape() == shape_t({1, 3, 1, 4}));        // size 3: unchanged
    CHECK(s.squeeze(-2).shape() == shape_t({1, 3, 4}));
    CHECK_EQ(s.squeeze().at({2, 3}), 11);
}

static void const_and_empty() {
    cognitive::log::set_level(spdlog::level::off);
    const auto a = iota({2, 3});
    CHECK(a.reshape({3, 2}).is_read_only());
    CHECK(a.flatten().is_read_only());
    CHECK(a.permute({1, 0}).is_read_only());
    CHECK(a.unsqueeze(0).is_read_only());
    CHECK(a.squeeze().is_read_only());

    auto e = tensor<int>::zeros({0, 3});
    CHECK(e.reshape({3, 0}).shape() == shape_t({3, 0}));
    CHECK(e.reshape({0}).size() == 0);
}

int main() {
    reshape_contiguous();
    reshape_needs_stride_compat();
    flatten();
    permute_squeeze();
    const_and_empty();
    return test::exit_code();
}
