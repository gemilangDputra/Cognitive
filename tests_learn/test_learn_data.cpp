// data::make_batch in both layouts, its errors, and the old nn:: names.
#include <cognitive_learn/data/data.hpp>
#include <cognitive_learn/nn/trainer.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace data = cognitive::learn::data;
namespace nn = cognitive::learn::nn;

static_assert(std::is_same_v<nn::sample<float>, data::sample<float>>);
static_assert(std::is_same_v<nn::mini_batch<float>, data::mini_batch<float>>);
static_assert(std::is_same_v<nn::batch_layout, data::batch_layout>);

static tensor<float> make(shape_t s, std::vector<float> v) { return tensor<float>::from_flat(s, v); }

template<class F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    const std::vector<data::sample<float>> columns{{make({2, 1}, {1, 2}), make({1, 1}, {0})},
                                                   {make({2, 1}, {3, 4}), make({1, 1}, {1})}};
    const auto a = data::make_batch(columns);
    CHECK(a.input.shape() == (shape_t{2, 2}));
    CHECK(a.input.at({0, 1}) == 3.0f && a.input.at({1, 0}) == 2.0f);
    CHECK(a.target.shape() == (shape_t{1, 2}));

    const std::vector<data::sample<float>> rows{{make({2}, {1, 2}), make({1}, {0})},
                                                {make({2}, {3, 4}), make({1}, {1})}};
    const auto b = data::make_batch(rows, data::batch_layout::batch_first);
    CHECK(b.input.shape() == (shape_t{2, 2}));
    CHECK(b.input.at({1, 0}) == 3.0f);

    CHECK(throws([&] { data::make_batch(rows); }));                              // wrong layout
    CHECK(throws([&] { data::make_batch(std::vector<data::sample<float>>{}); }));  // empty
    CHECK(throws([&] { data::make_batch(columns, {0, 5}, 0, 2); }));             // bad index
    return test::exit_code();
}
