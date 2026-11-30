#pragma once

// Tiny dependency-free test helpers. Each test executable returns
// `test::exit_code()` from main(); CTest treats non-zero as failure.

#include <iostream>
#include <sstream>
#include <string>

namespace test {
    inline int& failures() {
        static int count = 0;
        return count;
    }

    inline int exit_code() {
        if (failures() == 0) {
            std::cout << "all checks passed\n";
            return 0;
        }
        std::cerr << failures() << " check(s) failed\n";
        return 1;
    }
}

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (!(expr)) {                                                       \
            ++test::failures();                                              \
            std::cerr << __FILE__ << ":" << __LINE__                         \
                      << ": CHECK failed: " #expr "\n";                      \
        }                                                                    \
    } while (0)

#define CHECK_EQ(actual, expected)                                           \
    do {                                                                     \
        const auto& a_ = (actual);                                           \
        const auto& e_ = (expected);                                         \
        if (!(a_ == e_)) {                                                   \
            ++test::failures();                                              \
            std::cerr << __FILE__ << ":" << __LINE__                         \
                      << ": CHECK_EQ failed: " #actual "\n--- actual:\n"     \
                      << a_ << "\n--- expected:\n" << e_ << "\n---\n";        \
        }                                                                    \
    } while (0)

#define CHECK_THROWS(expr, exception_type)                                   \
    do {                                                                     \
        bool caught_ = false;                                                \
        try { (void)(expr); }                                                \
        catch (const exception_type&) { caught_ = true; }                    \
        catch (...) {}                                                       \
        if (!caught_) {                                                      \
            ++test::failures();                                              \
            std::cerr << __FILE__ << ":" << __LINE__                         \
                      << ": expected " #exception_type " from: " #expr "\n"; \
        }                                                                    \
    } while (0)

/// Streams any printable object to a string.
template<typename Printable>
std::string to_text(const Printable& value) {
    std::ostringstream stream;
    stream << value;
    return stream.str();
}
