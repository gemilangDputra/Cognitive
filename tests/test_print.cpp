// Pretty printing and print_options.
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::print_options;
using cognitive::tensor;
using cognitive::layout;

static void basics() {
    CHECK_EQ(to_text(tensor<int>({1, 2, 3})), std::string("tensor([1, 2, 3])"));

    CHECK_EQ(to_text(tensor<double>({{1, 2, 3}, {4, 5, 6}})),
             std::string("tensor([[1., 2., 3.],\n        [4., 5., 6.]])"));

    // Floats align on the decimal point (numpy style).
    CHECK_EQ(to_text(tensor<double>({{1.5, 2.25}, {-3.0, 4.0}})),
             std::string("tensor([[ 1.5 ,  2.25],\n        [-3.  ,  4.  ]])"));

    CHECK_EQ(to_text(tensor<double>::full({}, 5.0)), std::string("tensor(5.)"));
    CHECK_EQ(to_text(tensor<float>::zeros({0, 3})), std::string("tensor([], shape=(0, 3))"));
    CHECK_EQ(to_text(tensor<bool>({true, false})), std::string("tensor([ true, false])"));

    CHECK_EQ(to_text(tensor<double>({0.1 + 0.2, 1.0 / 3.0})),
             std::string("tensor([0.3       , 0.33333333])"));
    CHECK_EQ(to_text(tensor<float>({0.3f, 0.1f})), std::string("tensor([0.3, 0.1])"));

    CHECK_EQ(to_text(tensor<double>({1e-5, 1.0, 3e9})),
             std::string("tensor([1.e-05, 1.e+00, 3.e+09])"));
    CHECK_EQ(to_text(tensor<double>({1.5, NAN, INFINITY, -2.0})),
             std::string("tensor([ 1.5,  nan,  inf, -2. ])"));

    // Blocks of 3-d tensors are separated by a blank line.
    CHECK_EQ(to_text(tensor<int>({{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}})),
             std::string("tensor([[[1, 2],\n         [3, 4]],\n\n        [[5, 6],\n         [7, 8]]])"));

    // Column-major storage still prints in logical order.
    auto cm = tensor<int>::from_flat({2, 2}, std::vector<int>{1, 2, 3, 4}, layout::column_major);
    CHECK_EQ(to_text(cm), std::string("tensor([[1, 2],\n        [3, 4]])"));

    tensor<float> w({1.f, 2.f}, cognitive::autograd::requires_grad);
    CHECK_EQ(to_text(w), std::string("tensor([1., 2.], requires_grad=true)"));
}

static void summary_and_wrapping() {
    std::vector<int> big(1001);
    std::iota(big.begin(), big.end(), 0);
    CHECK_EQ(to_text(tensor<int>::from_flat({1001}, big)),
             std::string("tensor([   0,    1,    2, ...,  998,  999, 1000])"));

    std::vector<double> row(30);
    std::iota(row.begin(), row.end(), 100.5);
    const std::string wrapped = to_text(tensor<double>::from_flat({30}, row));
    CHECK_EQ(wrapped,
             std::string("tensor([100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5, 108.5,\n"
                         "        109.5, 110.5, 111.5, 112.5, 113.5, 114.5, 115.5, 116.5, 117.5,\n"
                         "        118.5, 119.5, 120.5, 121.5, 122.5, 123.5, 124.5, 125.5, 126.5,\n"
                         "        127.5, 128.5, 129.5])"));
}

static void options() {
    tensor<double> t({1.0 / 3.0, 2.0});
    std::ostringstream os;

    CHECK_EQ(to_text(t), std::string("tensor([0.33333333, 2.        ])"));   // defaults

    os << print_options{.precision = 2};
    os << t;
    CHECK_EQ(os.str(), std::string("tensor([0.33, 2.  ])"));

    // Options belong to one stream; a fresh stream has the defaults.
    CHECK_EQ(to_text(t), std::string("tensor([0.33333333, 2.        ])"));

    // Summary options.
    std::vector<int> ten(10);
    std::iota(ten.begin(), ten.end(), 1);
    std::ostringstream summary;
    summary << print_options{.threshold = 5, .edgeitems = 2};
    summary << tensor<int>::from_flat({10}, ten);
    CHECK_EQ(summary.str(), std::string("tensor([ 1,  2, ...,  9, 10])"));

    // Metadata switches.
    tensor<int> a({{1, 2, 3}, {4, 5, 6}});
    std::ostringstream meta;
    meta << print_options{.linewidth = 200, .show_shape = true, .show_stride = true,
                          .show_offset = true, .show_layout = true};
    meta << a.slice(1, 1, 3);
    CHECK_EQ(meta.str(),
             std::string("tensor([[2, 3],\n        [5, 6]], shape=(2, 2), stride=(3, 1), "
                         "offset=1, layout=row_major, contiguous=false)"));

    // Reset by streaming default options.
    meta << print_options{};
    meta.str("");
    meta << a;
    CHECK_EQ(meta.str(), std::string("tensor([[1, 2, 3],\n        [4, 5, 6]])"));
}

static void print_option_wins() {
    tensor<double> t({1.0 / 3.0, 2.0});

    // print_option po(...); os << po;   (paren-initialised, first field = precision)
    cognitive::print_option po(3);
    std::ostringstream os;
    os << po;
    os << t;
    CHECK_EQ(os.str(), std::string("tensor([0.333, 2.   ])"));

    // std::setprecision does not change tensors, the print_option does ...
    std::ostringstream both;
    both << std::setprecision(10) << po << t;
    CHECK_EQ(both.str(), std::string("tensor([0.333, 2.   ])"));

    // ... and the print_option does not change the stream's own precision.
    std::ostringstream plain;
    plain << po << std::setprecision(4) << 1.0 / 3.0 << " " << t;
    CHECK_EQ(plain.str(), std::string("0.3333 tensor([0.333, 2.   ])"));
    CHECK_EQ(plain.precision(), std::streamsize{4});

    // Without any print_option the stream precision is ignored too.
    std::ostringstream none;
    none << std::setprecision(2) << t;
    CHECK_EQ(none.str(), std::string("tensor([0.33333333, 2.        ])"));
}

static void non_numeric_elements() {
    tensor<std::string> words({"a", "bcd"});
    CHECK_EQ(to_text(words), std::string("tensor([  a, bcd])"));
}

static void scoped_and_copyfmt() {
    tensor<double> t({1.0 / 3.0});
    std::ostringstream os;
    os << print_options{.precision = 3};
    {
        cognitive::scoped_print_options guard(os, {.precision = 1});
        os << t;
    }
    os << t;
    CHECK_EQ(os.str(), std::string("tensor([0.3])tensor([0.333])"));

    // copyfmt deep-copies the options, so both streams stay independent.
    std::ostringstream copy;
    copy.copyfmt(os);
    os << print_options{.precision = 5};
    copy.str("");
    copy << t;
    CHECK_EQ(copy.str(), std::string("tensor([0.333])"));
}

int main() {
    basics();
    summary_and_wrapping();
    options();
    print_option_wins();
    non_numeric_elements();
    scoped_and_copyfmt();
    return test::exit_code();
}
