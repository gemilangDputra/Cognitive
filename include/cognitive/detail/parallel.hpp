#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>


namespace cognitive::detail {
    /// Hardware threads (at least 1; `hardware_concurrency()` may return 0).
    inline std::size_t hardware_threads() noexcept {
        const std::size_t n = std::thread::hardware_concurrency();
        return n == 0 ? 1 : n;
    }

    /**
     * @brief Runs `fn(begin, end)` over `[0, count)` split across threads.
     *
     * Never uses more than `threads` (default: the hardware threads), and
     * never splits below `grain` items per thread, so small jobs stay on the
     * calling thread. `fn` must not throw and the ranges it gets are disjoint.
     */
    template<typename Fn>
    void parallel_for(std::size_t count, std::size_t grain, Fn&& fn,
                      std::size_t threads = hardware_threads()) {
        const std::size_t chunks =
            std::min(std::max<std::size_t>(threads, 1), grain == 0 ? count : count / grain);
        if (chunks <= 1) {
            fn(std::size_t{0}, count);
            return;
        }

        const std::size_t step = (count + chunks - 1) / chunks;
        std::vector<std::jthread> workers;
        workers.reserve(chunks - 1);
        for (std::size_t begin = step; begin < count; begin += step) {
            workers.emplace_back([&fn, begin, end = std::min(begin + step, count)] { fn(begin, end); });
        }
        fn(std::size_t{0}, std::min(step, count));   // the caller takes the first chunk
    }
}
