#pragma once

#include <cmath>
#include <vector>

#include <check.hpp>
#include <cognitive_wave/signal/signal.hpp>

/// True when the mono signal holds `expected`, within `eps`.
inline bool near(const cognitive::wave::signal& s, const std::vector<float>& expected, float eps = 1e-5f) {
    const std::vector<float> x = s.to_vector();
    if (x.size() != expected.size()) return false;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!(std::fabs(x[i] - expected[i]) <= eps)) return false;
    }
    return true;
}

inline cognitive::wave::signal mono(const std::vector<float>& x, std::size_t rate = 8) {
    return cognitive::wave::signal::from_samples(x, rate);
}
