#pragma once

// Helpers for the v0.5 tests: tensor contents as a vector, tolerant comparison.

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <vector>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

namespace test {
    /// Logical (row-major) contents as doubles, whatever the layout and strides.
    template<typename T>
    std::vector<double> flat(const cognitive::tensor<T>& t) {
        const auto in = t.request_read();
        const auto& shape = t.shape();
        const auto& stride = t.stride();
        std::vector<double> v;
        v.reserve(t.size());
        if (t.size() == 0) return v;
        std::vector<std::size_t> index(shape.size(), 0);
        for (;;) {
            std::size_t at = t.offset();
            for (std::size_t d = 0; d < shape.size(); ++d) at += index[d] * stride[d];
            v.push_back(static_cast<double>(in.data()[at]));
            std::size_t d = shape.size();
            for (;;) {
                if (d == 0) return v;
                --d;
                if (++index[d] < shape[d]) break;
                index[d] = 0;
            }
        }
    }

    inline bool close(const std::vector<double>& a, const std::vector<double>& b, double tol = 1e-6) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (std::isnan(a[i]) || std::isnan(b[i])) {
                if (std::isnan(a[i]) != std::isnan(b[i])) return false;
            } else if (std::abs(a[i] - b[i]) > tol * std::max(1.0, std::abs(b[i]))) {
                return false;
            }
        }
        return true;
    }

    template<typename T>
    bool same_values(const cognitive::tensor<T>& t, std::initializer_list<double> expected, double tol = 1e-6) {
        const auto got = flat(t);
        const bool ok = close(got, std::vector<double>(expected), tol);
        if (!ok) {
            std::cerr << "  got     :";
            for (double v : got) std::cerr << ' ' << v;
            std::cerr << "\n  expected:";
            for (double v : expected) std::cerr << ' ' << v;
            std::cerr << '\n';
        }
        return ok;
    }

    template<typename T>
    bool same_values(const cognitive::tensor<T>& a, const cognitive::tensor<T>& b, double tol = 1e-6) {
        return a.shape() == b.shape() && close(flat(a), flat(b), tol);
    }
}

#define CHECK_VALUES(tensor_expr, ...) CHECK(test::same_values((tensor_expr), __VA_ARGS__))
