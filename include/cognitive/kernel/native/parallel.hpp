#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <mutex>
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
        // An exception that leaves a thread calls std::terminate: keep the first one and
        // rethrow it on the caller once every worker has been joined.
        std::exception_ptr error;
        std::mutex error_mutex;
        const auto run = [&](std::size_t begin, std::size_t end) noexcept {
            try {
                fn(begin, end);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) error = std::current_exception();
            }
        };
        {
            std::vector<std::jthread> workers;
            workers.reserve(chunks - 1);
            for (std::size_t begin = step; begin < count; begin += step) {
                workers.emplace_back(run, begin, std::min(begin + step, count));
            }
            run(std::size_t{0}, std::min(step, count));   // the caller takes the first chunk
        }
        if (error) std::rethrow_exception(error);
    }
}
