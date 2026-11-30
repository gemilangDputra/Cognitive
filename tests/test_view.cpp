// Views (a tensor shares storage with its source), const views, indexing
// with negative indices and slices, broadcasting.
#include <cstddef>
#include <string>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::slice;
using cognitive::tensor;

static void metadata() {
    tensor<int> a({{1, 2, 3}, {4, 5, 6}});

    auto t = a.transpose(0, 1);
    CHECK(t.shape() == shape_t({3, 2}));
    CHECK(t.stride() == shape_t({1, 3}));
    CHECK_EQ(t.at({2, 1}), 6);
    CHECK(!cognitive::properties::is_contiguous(t));
    CHECK(cognitive::properties::is_permuted_contiguous(t));

    auto last = a.transpose(-2, -1);            // negative dims like numpy
    CHECK(last.shape() == shape_t({3, 2}));

    auto row1 = a.slice(0, 1, 2);
    CHECK(row1.shape() == shape_t({1, 3}));
    CHECK_EQ(row1.offset(), std::size_t{3});
    CHECK_EQ(row1.at({0, 2}), 6);
    CHECK(cognitive::properties::is_contiguous(row1));

    auto cols = a.slice(1, 1, 3);
    CHECK_EQ(cols.offset(), std::size_t{1});
    CHECK(!cognitive::properties::is_contiguous(cols));

    auto whole = a.view();                      // view() is a tensor too
    CHECK(whole.shape() == a.shape() && whole.stride() == a.stride());
    CHECK(whole.shares_storage_with(a));

    // Views of views compose.
    auto nested = a.transpose(0, 1).slice(0, 1, 3);
    CHECK(nested.shape() == shape_t({2, 2}));
    CHECK_EQ(nested.at({0, 0}), 2);
    CHECK_EQ(nested.at({1, 1}), 6);
}

static void errors() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<int> a({{1, 2, 3}, {4, 5, 6}});
    CHECK_THROWS(a.transpose(0, 2), std::out_of_range);
    CHECK_THROWS(a.slice(0, 1, 3), std::out_of_range);
    CHECK_THROWS(a.slice(1, 2, 1), std::out_of_range);
    CHECK_THROWS(a.slice(5, 0, 1), std::out_of_range);
    CHECK_THROWS(a.at({2, 0}), std::out_of_range);
    CHECK_THROWS(a.at({0}), std::invalid_argument);
    CHECK_THROWS(a(2, 0), std::out_of_range);
    CHECK_THROWS(a(0), std::invalid_argument);
    CHECK_THROWS(a(0, 0, 0), std::invalid_argument);
    CHECK_THROWS(a.select(0, 5), std::out_of_range);
    CHECK_THROWS(a.slice(0, slice{.step = 0}), std::invalid_argument);
    CHECK_THROWS(a.broadcast_to({3}), std::invalid_argument);
}

static void sharing() {
    tensor<int> a({{1, 2, 3}, {4, 5, 6}});
    auto v = a.slice(1, 1, 3);
    CHECK(v.shares_storage_with(a));

    v.fill(0);                                   // write through the view...
    CHECK_EQ(a.at({0, 0}), 1);                   // ...untouched elements stay
    CHECK_EQ(a.at({0, 1}), 0);                   // ...and the tensor sees it
    CHECK_EQ(a.at({1, 2}), 0);

    // Copying gives another handle; copy() gives new storage.
    tensor<int> v2 = v;
    CHECK(v2.shares_storage_with(a));
    auto packed = a.transpose(0, 1).copy();
    CHECK(!packed.shares_storage_with(a));
    CHECK(packed.shape() == shape_t({3, 2}));
    CHECK_EQ(packed.at({0, 1}), 4);
    CHECK_EQ(packed.at({2, 0}), 0);
    CHECK(cognitive::properties::is_contiguous(packed));
}

static void lifetime() {
    tensor<int> survivor = tensor<int>({1, 2, 3}).view();   // source dies here
    CHECK_EQ(survivor.at({2}), 3);                          // storage did not
}

static void const_views() {
    cognitive::log::set_level(spdlog::level::off);
    tensor<int> a({{1, 2}, {3, 4}});
    const tensor<int>& ca = a;

    auto cv = ca.view();                          // const in -> const view out
    CHECK(cv.is_read_only());
    CHECK(ca.transpose(0, 1).is_read_only());
    CHECK(ca.slice(0, 0, 1).is_read_only());
    CHECK(ca.select(0, 0).is_read_only());
    CHECK(ca(slice{}, 0).is_read_only());
    CHECK(!a.view().is_read_only());              // non-const in -> writable
    CHECK(a.as_const().is_read_only());

    CHECK_THROWS(cv.fill(0), std::logic_error);
    CHECK_THROWS(cv.request_write(), std::logic_error);
    CHECK_THROWS(cv(0, 0) = 5, std::logic_error);

    // Constness sticks: copies and views of a const view are const too.
    tensor<int> again = cv;
    CHECK(again.is_read_only());
    CHECK(cv.slice(0, 0, 1).is_read_only());
    CHECK(cv.transpose(0, 1).is_read_only());

    // copy() is a fresh, writable tensor.
    auto w = cv.copy();
    CHECK(!w.is_read_only());
    w.fill(7);
    CHECK_EQ(a.at({0, 0}), 1);

    // The source is still writable and the const view sees the change.
    a.fill(8);
    CHECK_EQ(cv.at({1, 1}), 8);
}

static void indexing() {
    tensor<int> a({{1, 2, 3}, {4, 5, 6}});

    CHECK_EQ(int(a(0, 1)), 2);
    CHECK_EQ(int(a(-1, -1)), 6);                  // negative index
    CHECK_EQ(int(a(1, -3)), 4);
    a(0, 0) = 10;                                 // assignment through element_ref
    CHECK_EQ(a.at({0, 0}), 10);
    const tensor<int>& ca = a;
    CHECK_EQ(ca(0, 0), 10);                       // const: value

    CHECK(a.select(0, 1).shape() == shape_t({3}));          // row view
    CHECK_EQ(a.select(0, -1).at({2}), 6);
    CHECK_EQ(a.select(0, 0).select(0, 1).item(), 2);                  // 0-d tensor
    a.select(0, 1).fill(0);
    CHECK_EQ(a.at({1, 0}), 0);

    tensor<int> b({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
    auto col = b(slice{}, 1);                     // all rows, column 1
    CHECK(col.shape() == shape_t({3}));
    CHECK_EQ(col.at({2}), 8);
    CHECK(col.shares_storage_with(b));

    auto block = b(slice{1, 3}, slice{0, 2});
    CHECK(block.shape() == shape_t({2, 2}));
    CHECK_EQ(block.at({0, 0}), 4);
    CHECK_EQ(block.at({1, 1}), 8);

    auto tail = b(slice{-2});                     // last two rows
    CHECK(tail.shape() == shape_t({2, 3}));
    CHECK_EQ(tail.at({0, 0}), 4);

    auto stepped = b.slice(0, slice{.step = 2});           // rows 0 and 2
    CHECK(stepped.shape() == shape_t({2, 3}));
    CHECK_EQ(stepped.at({1, 0}), 7);

    auto clamped = b.slice(0, slice{1, 100});              // too long: clamped, not an error
    CHECK(clamped.shape() == shape_t({2, 3}));
    auto empty = b.slice(0, slice{2, 1});
    CHECK_EQ(empty.size(), std::size_t{0});

    auto sub = b.slice(1, slice{0, 3, 2});        // dim + slice overload
    CHECK(sub.shape() == shape_t({3, 2}));
    CHECK_EQ(sub.at({0, 1}), 3);

    auto picked = b.select(1, -1);
    CHECK(picked.shape() == shape_t({3}));
    CHECK_EQ(picked.at({0}), 3);

    b(slice{}, 2).fill(-1);                       // write through an indexed view
    CHECK_EQ(b.at({1, 2}), -1);
}

static void broadcasting() {
    tensor<int> row({1, 2, 3});
    auto b = row.broadcast_to({2, 3});
    CHECK(b.shape() == shape_t({2, 3}));
    CHECK(b.stride() == shape_t({0, 1}));         // only shape/stride changed
    CHECK(b.shares_storage_with(row));
    CHECK_EQ(b.at({1, 2}), 3);

    const std::vector<int> col_values{1, 2};
    auto col = tensor<int>::from_flat({2, 1}, col_values);   // {{1}, {2}} is ambiguous
    auto c = col.broadcast_to({2, 3});
    CHECK(c.stride() == shape_t({1, 0}));
    CHECK_EQ(c.at({1, 2}), 2);

    auto packed = b.copy();                       // copy() materialises it
    CHECK(!packed.shares_storage_with(row));
    CHECK(cognitive::properties::is_contiguous(packed));
}

int main() {
    metadata();
    errors();
    sharing();
    lifetime();
    const_views();
    indexing();
    broadcasting();
    return test::exit_code();
}
