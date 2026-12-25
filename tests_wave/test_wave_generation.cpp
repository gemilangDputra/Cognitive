#include <stdexcept>

#include <cognitive_wave/generation/discrete.hpp>
#include <cognitive_wave/generation/noise.hpp>
#include <cognitive_wave/generation/periodic.hpp>

#include "wave_check.hpp"

using namespace cognitive;

int main() {
    const wave::periodic_options o{.sample_rate = 8};
    CHECK(near(wave::sine_wave(2, 0.5, o), {0, 1, 0, -1}));
    CHECK(near(wave::cosine_wave(2, 0.5, o), {1, 0, -1, 0}));
    CHECK(near(wave::square_wave(2, 0.5, o), {1, 1, -1, -1}));
    CHECK(near(wave::sawtooth_wave(2, 0.5, o), {-1, -0.5f, 0, 0.5f}));
    CHECK(near(wave::triangle_wave(2, 0.5, o), {-1, 0, 1, 0}));
    CHECK(near(wave::pulse_wave(2, 0.5, 0.25, o), {1, 0, 0, 0}));

    const wave::discrete_options d{.sample_rate = 8, .amplitude = 2.0f};
    CHECK(near(wave::impulse(0.5, 1, d), {0, 2, 0, 0}));
    CHECK(near(wave::step_signal(0.5, 2, d), {0, 0, 2, 2}));
    CHECK(near(wave::ramp_signal(0.5, 1, d), {0, 0, 1, 2}));

    const wave::noise_options n{.amplitude = 0.5f, .channels = 2, .seed = 7};
    const auto a = wave::white_noises(0.1, n);
    CHECK(a.to_vector() == wave::white_noises(0.1, n).to_vector());
    CHECK(a.peak() <= 0.5f && a.peak() > 0.4f);
    CHECK(a.channels() == 2 && a.frames() == 4410);

    CHECK_THROWS(wave::sine_wave(1, 0.0), std::invalid_argument);
    CHECK_THROWS(wave::sine_wave(-1, 1.0), std::invalid_argument);
    CHECK_THROWS(wave::pulse_wave(1, 1.0, 1.5), std::invalid_argument);
    CHECK_THROWS(wave::impulse(0.5, 4, d), std::out_of_range);
    return test::exit_code();
}
