#pragma once

#include <cstdint>
#include <mutex>
#include <random>

namespace cognitive::random {
    /// One engine shared by the whole library, so `seed()` makes `rand` /
    /// `randn` / `randint` reproducible. Generation takes `engine_mutex()`.
    inline std::mutex& engine_mutex() {
        static std::mutex m;
        return m;
    }

    inline std::mt19937_64& engine() {
        static std::mt19937_64 e{std::random_device{}()};
        return e;
    }

    /// Makes the random factories deterministic.
    inline void seed(std::uint64_t value) {
        std::lock_guard<std::mutex> lock(engine_mutex());
        engine().seed(value);
    }
}
