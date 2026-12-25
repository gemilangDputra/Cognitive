// parallel_for and the multi-threaded native matmul.
#include <atomic>
#include <cmath>
#include <cstddef>
#include <vector>

#include <cognitive/cognitive.hpp>
#include <cognitive/kernel/native/parallel.hpp>

#include <stdexcept>

#include "check.hpp"

using cognitive::tensor;

static void parallel_for_covers_everything() {
    for (std::size_t threads : {1u, 2u, 4u, 8u}) {
        for (std::size_t count : {0u, 1u, 7u, 100u, 1001u}) {
            std::vector<std::atomic<int>> hits(count);
            cognitive::detail::parallel_for(count, 1, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) hits[i]++;
            }, threads);
            bool exact = true;
            for (auto& h : hits) exact = exact && h.load() == 1;
            CHECK(exact);                              // every index visited exactly once
        }
    }
    // Small jobs stay on the calling thread (grain larger than the count).
    std::atomic<int> calls{0};
    cognitive::detail::parallel_for(10, 100, [&](std::size_t, std::size_t) { ++calls; }, 8);
    CHECK_EQ(calls.load(), 1);
}

static void big_matmul_matches_reference() {
    const std::size_t M = 130, K = 70, N = 90;          // above the parallel threshold
    auto a = tensor<double>::rand({M, K});
    auto b = tensor<double>::rand({K, N});
    auto c = a.matmul(b);
    CHECK(c.shape() == cognitive::shape_t({M, N}));

    bool ok = true;
    for (std::size_t i = 0; i < M && ok; i += 13) {
        for (std::size_t j = 0; j < N; j += 7) {
            double ref = 0;
            for (std::size_t k = 0; k < K; ++k) ref += a.at({i, k}) * b.at({k, j});
            ok = ok && std::abs(ref - c.at({i, j})) < 1e-9;
        }
    }
    CHECK(ok);
}

static void exceptions_reach_the_caller() {
    for (std::size_t failing : {0u, 50u, 99u}) {                          // caller's chunk and workers
        CHECK_THROWS(cognitive::detail::parallel_for(100, 1, [&](std::size_t b, std::size_t e) {
            if (failing >= b && failing < e) throw std::runtime_error("boom");
        }, 4), std::runtime_error);
    }
}

int main() {
    cognitive::log::set_level(spdlog::level::off);
    parallel_for_covers_everything();
    big_matmul_matches_reference();
    exceptions_reach_the_caller();
    return test::exit_code();
}
