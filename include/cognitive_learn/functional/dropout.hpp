#pragma once

/**
 * @file functional/dropout.hpp
 * @brief Dropout: while training, zero each element with probability `p` and scale the rest by `1 / (1 - p)`.
 *
 *     auto y = functional::dropout(x, 0.3);          // training (the default)
 *     auto z = functional::dropout(x, 0.3, false);   // evaluation: returns x unchanged
 *
 * The scaling keeps the expected value of every element, so nothing has to change at evaluation time.
 * `p` must be in [0, 1]; with `p == 0`, or when not training, `x` itself is returned. With `p == 1`
 * everything is zero. The mask comes from the library random engine, so `cognitive::random::seed`
 * makes it reproducible.
 *
 * Gradient: the same mask, applied to the incoming gradient. Dropped elements receive 0.
 */

#include <cmath>
#include <cstddef>
#include <mutex>
#include <random>
#include <vector>

#include <cognitive/tensor/random.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::functional {
    /// Randomly zeroes elements of `x` with probability `p` (see the file comment).
    template<typename T> requires properties::can_float_math<T>
    tensor<T> dropout(const tensor<T>& x, double p = 0.5, bool training = true) {
        if (!(p >= 0.0 && p <= 1.0)) log::raise<log::code::dropout_probability>("dropout()", p);
        if (!training || p == 0.0) return x;

        const double keep = 1.0 - p;
        std::vector<T> mask(x.size(), T{});
        if (keep > 0.0) {
            const T scale = static_cast<T>(1.0 / keep);
            std::lock_guard<std::mutex> lock(cognitive::random::engine_mutex());
            std::bernoulli_distribution kept(keep);
            for (T& m : mask) {
                if (kept(cognitive::random::engine())) m = scale;
            }
        }
        const tensor<T> m = tensor<T>::from_flat(x.shape(), mask);
        return x * m;
    }
}

namespace cognitive::learn::functional {
    /// OpenCL form: the mask is drawn on the device, so it differs from the CPU one for the same seed.
    template<typename T> requires properties::can_float_math<T>
    tensor<T, device::kind::opencl> dropout(const tensor<T, device::kind::opencl>& x, double p = 0.5, bool training = true) {
        if (!(p >= 0.0 && p <= 1.0)) log::raise<log::code::dropout_probability>("dropout()", p);
        if (!training || p == 0.0 || x.size() == 0) return x;
        const double keep = 1.0 - p;
        const T scale = keep > 0.0 ? static_cast<T>(1.0 / keep) : T{0};
        const auto mask = (tensor<T, device::kind::opencl>::rand(x.shape()) < static_cast<T>(keep)).template astype<T>();
        return x * (mask * scale);
    }
}
