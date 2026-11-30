// Thread-safety of the shared storage. Run it under ThreadSanitizer with
//   cmake -B build-tsan -DCOGNITIVE_SANITIZER=thread && cmake --build build-tsan
#include <atomic>
#include <chrono>
#include <cstddef>
#include <sstream>
#include <thread>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::tensor;

// Writers fill the whole tensor with one value at a time through their own
// views while readers (direct access, copies and printing) check that they
// never see a half-written, mixed state.
static void readers_and_writers() {
    auto t = tensor<int>::zeros({64, 64});
    std::atomic<bool> stop{false};
    std::atomic<int> torn_reads{0};
    std::atomic<long> reads{0};

    auto all_equal = [](const int* data, std::size_t count) {
        for (std::size_t i = 1; i < count; ++i)
            if (data[i] != data[0]) return false;
        return true;
    };

    // std::shared_mutex may favour readers (glibc does), so readers pause
    // between reads; otherwise they can starve the writers on few cores.
    const auto pause = std::chrono::microseconds(200);

    std::vector<std::thread> threads;

    for (int w = 0; w < 3; ++w) {
        threads.emplace_back([&, w] {
            auto view = t.view();                       // each thread: own view
            for (int i = 1; i <= 60; ++i) view.fill(w * 1000 + i);
        });
    }

    for (int r = 0; r < 2; ++r) {
        threads.emplace_back([&] {
            auto view = t.view();
            while (!stop) {
                auto access = view.request_read();
                if (!all_equal(access.data(), view.size())) ++torn_reads;
                ++reads;
                std::this_thread::sleep_for(pause);
            }
        });
    }

    threads.emplace_back([&] {                          // copy while others write
        auto view = t.view();
        while (!stop) {
            tensor<int> snapshot = view.copy();
            auto access = snapshot.request_read();
            if (!all_equal(access.data(), snapshot.size())) ++torn_reads;
            std::this_thread::sleep_for(pause);
        }
    });

    threads.emplace_back([&] {                          // print while others write
        auto view = t.slice(0, 0, 1);
        while (!stop) {
            std::ostringstream os;
            os << view;
            if (os.str().rfind("tensor(", 0) != 0) ++torn_reads;
            std::this_thread::sleep_for(pause);
        }
    });

    // Writers are the first three threads; wait for them, then stop the rest.
    for (int i = 0; i < 3; ++i) threads[static_cast<std::size_t>(i)].join();
    stop = true;
    for (std::size_t i = 3; i < threads.size(); ++i) threads[i].join();

    CHECK_EQ(torn_reads.load(), 0);
    CHECK(reads.load() > 0);
}

// Disjoint views of one storage can be written from different threads.
static void disjoint_views() {
    auto t = tensor<int>::zeros({4, 1000});
    std::vector<std::thread> threads;
    for (std::ptrdiff_t row = 0; row < 4; ++row) {
        threads.emplace_back([&, row] {
            auto view = t.slice(0, static_cast<std::size_t>(row),
                                static_cast<std::size_t>(row) + 1);
            for (int i = 0; i < 20; ++i) view.fill(static_cast<int>(row) + 1);
        });
    }
    for (auto& th : threads) th.join();

    for (std::size_t row = 0; row < 4; ++row)
        for (std::size_t col = 0; col < 1000; ++col)
            CHECK_EQ(t.at({row, col}), static_cast<int>(row) + 1);
}

// Binary operations lock both operands: views of one storage are locked once,
// and two threads combining the same pair in opposite order do not deadlock.
static void binary_ops_under_writes() {
    auto a = tensor<int>::ones({32, 32});
    auto b = tensor<int>::ones({32, 32});
    std::atomic<bool> stop{false};
    std::atomic<int> torn{0};

    std::thread writer([&] {
        auto va = a.view();
        auto vb = b.view();
        for (int i = 1; i <= 200; ++i) { va.fill(i); vb.fill(i); }
        stop = true;
    });

    auto worker = [&](bool swap) {
        while (!stop) {
            tensor<int> r = swap ? (b + a) : (a + b);          // two storages, opposite order
            {
                auto access = r.request_read();                 // released before the next op
                for (std::size_t i = 1; i < r.size(); ++i)
                    if (access.data()[i] != access.data()[0]) { ++torn; break; }
            }
            tensor<int> s = a + a.transpose(0, 1);              // one shared storage
            (void)s;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    };
    std::thread t1(worker, false), t2(worker, true);
    writer.join(); t1.join(); t2.join();
    // Reaching this line means no deadlock. Both inputs are read under their
    // locks at the same time and each is uniform, so the sum must be uniform.
    CHECK_EQ(torn.load(), 0);
}

int main() {
    readers_and_writers();
    disjoint_views();
    binary_ops_under_writes();
    return test::exit_code();
}
