#pragma once

/**
 * @file common/parallel.hpp
 * @brief Host threads shared by the forests and nearest-neighbour search.
 */

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include <cognitive_learn/module.hpp>

namespace cognitive::learn::detail {
    /**
     * @brief Runs `worker(i)` for every i in [0, count) on up to `n_jobs` threads.
     * @param n_jobs zero means one per hardware thread.
     * @param make_worker called once per thread, so a worker can own scratch buffers.
     * The first exception of a worker is thrown again on the calling thread.
     */
    template<class MakeWorker>
    void parallel_for(std::size_t count, std::size_t n_jobs, MakeWorker make_worker) {
        if (count == 0) return;
        std::atomic<std::size_t> next{0};
        std::exception_ptr failure;
        std::mutex failure_mutex;
        const auto run = [&] {
            try {
                auto worker = make_worker();
                for (std::size_t i = next++; i < count; i = next++) worker(i);
            } catch (...) {
                const std::lock_guard lock(failure_mutex);
                failure = std::current_exception();
            }
        };

        std::size_t jobs = n_jobs != 0 ? n_jobs : std::thread::hardware_concurrency();
        jobs = std::clamp<std::size_t>(jobs, 1, count);
        {
            std::vector<std::jthread> threads;   // joined at the end of this scope
            threads.reserve(jobs - 1);
            for (std::size_t i = 1; i < jobs; ++i) threads.emplace_back(run);
            run();
        }
        if (failure) std::rethrow_exception(failure);
    }
}
