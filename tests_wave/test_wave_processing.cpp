#include <limits>
#include <stdexcept>

#include <cognitive_wave/processing/amplitude.hpp>
#include <cognitive_wave/processing/mix.hpp>
#include <cognitive_wave/processing/resize.hpp>
#include <cognitive_wave/processing/time.hpp>
#include <cognitive_wave/processing/window.hpp>

#include "wave_check.hpp"

using namespace cognitive;

int main() {
    auto s = mono({1, -2, 0.5f, 0});
    s.metadata().title = "t";

    CHECK(near(s.normalize(), {0.5f, -1, 0.25f, 0}));
    CHECK(s.normalize().metadata().title == "t");
    CHECK(near(s.rescale(0, 3), {3, 0, 2.5f, 2}));
    CHECK(near(mono({0, 0}).normalize(), {0, 0}));
    CHECK(near(mono({5, 5}).rescale(0, 1), {0.5f, 0.5f}));

    CHECK(near(s.shift(1), {0, 1, -2, 0.5f}));
    CHECK(near(s.shift(-1, 9), {-2, 0.5f, 0, 9}));
    CHECK(near(s.shift(10), {0, 0, 0, 0}));
    CHECK(near(s.shift(std::numeric_limits<std::ptrdiff_t>::min()), {0, 0, 0, 0}));
    CHECK(near(s.reverse(), {0, 0.5f, -2, 1}));
    CHECK(near(s.pad(1, 2, 7), {7, 1, -2, 0.5f, 0, 7, 7}));
    CHECK(near(s.crop(1, 2), {-2, 0.5f}));

    CHECK(near(mono({1, 1, 1, 1, 1}).window(), {0, 0.5f, 1, 0.5f, 0}));
    CHECK(near(mono({1, 1, 1}).window(wave::window_type::hamming), {0.08f, 1, 0.08f}));
    CHECK(near(mono({1, 1, 1}).window(wave::window_type::blackman), {0, 1, 0}));
    CHECK(wave::window_values(wave::window_type::bartlett, 1).at({0}) == 1.0f);

    CHECK(near(s.mix(mono({1, 1}), 1.0f, 2.0f), {3, 0, 0.5f, 0}));
    // Mono into stereo, and a signal with itself.
    const auto stereo = wave::signal::from_samples(std::vector<float>{1, 2, 3, 4}, 8, 2);
    CHECK((stereo.mix(mono({1, 1})).to_vector() == std::vector<float>{2, 3, 4, 5}));
    CHECK(near(s.mix(s), {2, -4, 1, 0}));
    CHECK((stereo.reverse().to_vector() == std::vector<float>{3, 4, 1, 2}));

    // In place writes into the shared samples; the source of the other forms is untouched.
    auto x = mono({1, -2});
    auto handle = x;
    x.normalize_inplace();
    CHECK(near(handle, {0.5f, -1}));
    x.reverse_inplace().shift_inplace(1).rescale_inplace(0, 1).window_inplace(wave::window_type::rectangular);
    CHECK(near(handle, {1, 0}));
    CHECK(near(s, {1, -2, 0.5f, 0}));
    // In place on a signal that views a transposed tensor.
    tensor<float> planar({{1.f, 2.f}, {3.f, 4.f}});
    auto view = wave::signal::from_tensor(planar.transpose(0, 1), 8);
    view.reverse_inplace();
    CHECK(planar.at({0, 0}) == 2.f && planar.at({1, 1}) == 3.f);

    CHECK_THROWS(s.crop(3, 2), std::out_of_range);
    CHECK_THROWS(s.crop(0, 0), std::out_of_range);
    CHECK_THROWS(s.normalize(0), std::invalid_argument);
    CHECK_THROWS(mono({std::numeric_limits<float>::infinity()}).normalize(), std::invalid_argument);
    CHECK_THROWS(s.mix(mono({1}, 9)), std::invalid_argument);
    CHECK_THROWS(stereo.mix(wave::signal(2, 3, 8)), std::invalid_argument);
    return test::exit_code();
}
