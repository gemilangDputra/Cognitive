#include <stdexcept>

#include <cognitive_wave/signal/signal.hpp>

#include "wave_check.hpp"

using namespace cognitive;

int main() {
    wave::signal s(4, 2, 8000);
    CHECK(s.frames() == 4 && s.channels() == 2 && s.size() == 8 && s.sample_rate() == 8000);
    CHECK(std::fabs(s.duration() - 0.0005) < 1e-12);

    // Copies are handles, clone() is deep.
    wave::signal alias = s;
    wave::signal deep = s.clone();
    s.data()(1, 0) = 0.5f;
    CHECK(alias.at(1, 0) == 0.5f);
    CHECK(deep.at(1, 0) == 0.0f);
    CHECK(s.channel(0).at({1}) == 0.5f);
    CHECK(s.peak() == 0.5f);

    // from_tensor shares storage; a 1-d tensor is mono; views with any stride work.
    tensor<float> t({1.f, 2.f, 3.f});
    auto m = wave::signal::from_tensor(t, 8);
    CHECK(m.channels() == 1 && m.frames() == 3);
    t(0) = 9.f;
    CHECK(m.at(0) == 9.f);
    tensor<float> planar({{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}});
    auto p = wave::signal::from_tensor(planar.transpose(0, 1), 8);
    CHECK((p.to_vector() == std::vector<float>{1, 4, 2, 5, 3, 6}));

    CHECK_THROWS(wave::signal(0), std::invalid_argument);
    CHECK_THROWS(wave::signal(1, 1, 0), std::invalid_argument);
    CHECK_THROWS(wave::signal::from_samples(std::vector<float>{1, 2, 3}, 8, 2), std::invalid_argument);
    CHECK_THROWS(s.channel(2), std::invalid_argument);
    return test::exit_code();
}
