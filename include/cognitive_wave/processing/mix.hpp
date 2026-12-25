#pragma once

#include <cognitive_wave/signal/signal.hpp>

/**
 * @file processing/mix.hpp
 * @brief Adding two signals.
 */

namespace cognitive::wave {
    /**
     * @brief `gain_a * a + gain_b * b`.
     *
     * The sample rates must be equal (E1206). The channel counts must be equal, or one of the
     * signals mono, which is then added to every channel (E1207). The result is as long as the
     * longer signal; the shorter one counts as silence after its end. The result is not clipped.
     * Metadata is taken from `a`.
     */
    signal mix(const signal& a, const signal& b, float gain_a = 1.0f, float gain_b = 1.0f);
}
