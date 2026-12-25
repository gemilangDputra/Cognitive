#pragma once

#include <cstddef>

#include <cognitive_wave/signal/signal.hpp>

/**
 * @file generation/periodic.hpp
 * @brief Periodic waveforms: sine, cosine, square, sawtooth, triangle, pulse.
 *
 * Lengths are in seconds (rounded to whole frames, at least one), frequencies in Hz, `phase` in
 * radians. Every channel gets the same samples. With p = fractional part of
 * (frequency * t + phase / 2 pi) and A = amplitude:
 *
 *   sine      A sin(2 pi p)
 *   cosine    A cos(2 pi p)
 *   square    +A for p < 0.5, else -A
 *   sawtooth  A (2p - 1), rising from -A
 *   triangle  -A at p = 0, +A at p = 0.5
 *   pulse     A for p < duty, else 0
 *
 * The shapes are ideal (not band limited), so sharp edges alias at high frequencies. A frequency
 * at or above sample_rate / 2 is allowed but warns (W1251).
 */

namespace cognitive::wave {
    struct periodic_options {
        std::size_t sample_rate = 44100;
        float amplitude = 1.0f;
        double phase = 0.0;
        std::size_t channels = 1;
    };

    signal sine_wave(double frequency, double duration, const periodic_options& options = {});
    signal cosine_wave(double frequency, double duration, const periodic_options& options = {});
    signal square_wave(double frequency, double duration, const periodic_options& options = {});
    signal sawtooth_wave(double frequency, double duration, const periodic_options& options = {});
    signal triangle_wave(double frequency, double duration, const periodic_options& options = {});
    /// `duty` is the part of each period that is high, in [0, 1].
    signal pulse_wave(double frequency, double duration, double duty = 0.5,
                      const periodic_options& options = {});
}
