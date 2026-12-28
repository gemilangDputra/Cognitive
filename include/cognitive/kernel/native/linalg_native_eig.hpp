#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <limits>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

#include <cognitive/kernel/native/linalg_native_factor.hpp>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file linalg_native_eig.hpp
 * @brief Built-in eigenvalue kernels (row-major n x n matrices). Each returns 0, or 1 if it did not converge.
 *
 *   eigh(n, a, w, v)     symmetric a: cyclic Jacobi; w ascending, v holds the eigenvectors in its columns
 *   schur(n, a, t, z)    a = z t z^T, z orthogonal, t quasi-upper-triangular (2 x 2 blocks for complex pairs):
 *                        Householder reduction to Hessenberg form, then Francis double-shift QR
 *   eig(n, a, w, v)      general a: the eigenvalues and unit eigenvectors, from the Schur form (float types)
 */

namespace cognitive::backend {
    struct native_eig {
        template<class T>
        static int eigh(std::size_t n, const T* a, T* w, T* v) {
            std::vector<T> s(a, a + n * n), vv(n * n, T{});
            for (std::size_t i = 0; i < n; ++i) vv[i * n + i] = T{1};
            const T scale = normalize(s);
            const T eps = properties::epsilon<T>();
            T frobenius_sq{};
            for (const T& x : s) frobenius_sq = static_cast<T>(frobenius_sq + x * x);
            const T negligible = static_cast<T>(eps * static_cast<T>(functor::sqrt{}(frobenius_sq)));
            bool converged = false;
            for (int sweep = 0; sweep < 100 && !converged; ++sweep) {
                converged = true;
                for (std::size_t p = 0; p + 1 < n; ++p) {
                    for (std::size_t q = p + 1; q < n; ++q) {
                        const T apq = s[p * n + q];
                        if (!(functor::abs{}(apq) > negligible)) continue;
                        converged = false;
                        const T theta = static_cast<T>((s[q * n + q] - s[p * n + p]) / (apq + apq));
                        const T t = static_cast<T>((theta < T{} ? -T{1} : T{1}) /
                            (functor::abs{}(theta) + functor::sqrt{}(static_cast<T>(T{1} + theta * theta))));
                        const T c = static_cast<T>(T{1} / functor::sqrt{}(static_cast<T>(T{1} + t * t)));
                        const T sn = static_cast<T>(c * t);
                        rotate_columns(s, n, p, q, c, sn);
                        for (std::size_t j = 0; j < n; ++j) {
                            const T x = s[p * n + j], y = s[q * n + j];
                            s[p * n + j] = static_cast<T>(c * x - sn * y);
                            s[q * n + j] = static_cast<T>(sn * x + c * y);
                        }
                        s[p * n + q] = s[q * n + p] = T{};
                        rotate_columns(vv, n, p, q, c, sn);
                    }
                }
            }
            if (!converged) return 1;
            std::vector<std::size_t> order(n);
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::stable_sort(order.begin(), order.end(),
                             [&](std::size_t x, std::size_t y) { return s[x * n + x] < s[y * n + y]; });
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t j = order[k];
                w[k] = static_cast<T>(s[j * n + j] * scale);
                for (std::size_t i = 0; i < n; ++i) v[i * n + k] = vv[i * n + j];
            }
            return 0;
        }

        template<class T>
        static int schur(std::size_t n, const T* a, T* t, T* z) {
            std::vector<T> h(a, a + n * n), q(n * n, T{});
            for (std::size_t i = 0; i < n; ++i) q[i * n + i] = T{1};
            const T scale = normalize(h);
            hessenberg(n, h, q);
            if (!francis(n, h, q)) return 1;
            for (std::size_t i = 0; i < n * n; ++i) {
                t[i] = static_cast<T>(h[i] * scale);
                z[i] = q[i];
            }
            return 0;
        }

        /// The QR iteration alone, for a Hessenberg `h` (already scaled) with `q` the basis of the reduction:
        /// `h` becomes the real Schur form, `q` collects the rotations. Used by the OpenCL tensor.
        template<class T>
        static int schur_hessenberg(std::size_t n, std::vector<T>& h, std::vector<T>& q) {
            return francis(n, h, q) ? 0 : 1;
        }

        template<std::floating_point T>
        static int eig(std::size_t n, const T* a, std::complex<T>* w, std::complex<T>* v) {
            std::vector<T> scaled(a, a + n * n), t(n * n), z(n * n);
            const T scale = normalize(scaled);
            if (const int info = schur(n, scaled.data(), t.data(), z.data())) return info;
            eig_from_schur(n, t.data(), z.data(), scale, w, v);
            return 0;
        }

        /// Eigenvalues and unit eigenvectors from a real Schur form `z t z^T` of a matrix with largest entry
        /// about 1; the eigenvalues are multiplied by `scale`. Also used by the Eigen backend.
        template<std::floating_point T>
        static void eig_from_schur(std::size_t n, const T* t, const T* z, T scale, std::complex<T>* w, std::complex<T>* v) {
            using C = std::complex<T>;
            // Make the Schur form complex and truly triangular: one unitary rotation per 2 x 2 block.
            std::vector<C> u(t, t + n * n), basis(z, z + n * n);
            for (std::size_t k = 0; k + 1 < n; ++k) {
                if (t[(k + 1) * n + k] == T{}) continue;
                const T b = t[k * n + k + 1], c = t[(k + 1) * n + k], d = t[(k + 1) * n + k + 1];
                const T p = (t[k * n + k] - d) / 2;
                const T disc = p * p + b * c;
                const C shift = disc < 0 ? C(p, std::sqrt(-disc)) : C(p + std::sqrt(disc), 0);   // lambda - d
                const T norm = std::hypot(std::abs(shift), c);
                const C g0 = shift / norm, g1 = C(c / norm, 0);
                for (std::size_t j = 0; j < n; ++j) {                     // rows: G^H U
                    const C x = u[k * n + j], y = u[(k + 1) * n + j];
                    u[k * n + j] = std::conj(g0) * x + std::conj(g1) * y;
                    u[(k + 1) * n + j] = -g1 * x + g0 * y;
                }
                for (auto* m : {&u, &basis}) {                            // columns: M G
                    for (std::size_t i = 0; i < n; ++i) {
                        const C x = (*m)[i * n + k], y = (*m)[i * n + k + 1];
                        (*m)[i * n + k] = x * g0 + y * g1;
                        (*m)[i * n + k + 1] = -x * std::conj(g1) + y * std::conj(g0);
                    }
                }
                u[(k + 1) * n + k] = C{};
                ++k;
            }

            // Back substitution on the triangular form, then back to the original basis.
            const T tiny = std::numeric_limits<T>::epsilon();          // the matrix is scaled to max |a| = 1
            const T large = T{1} / std::numeric_limits<T>::epsilon();
            std::vector<C> y(n);
            for (std::size_t j = 0; j < n; ++j) {
                const C lambda = u[j * n + j];
                w[j] = lambda * scale;
                std::fill(y.begin(), y.end(), C{});
                y[j] = T{1};
                for (std::size_t i = j; i-- > 0;) {
                    C sum{};
                    for (std::size_t l = i + 1; l <= j; ++l) sum += u[i * n + l] * y[l];
                    C den = u[i * n + i] - lambda;
                    if (std::abs(den) < tiny) den = tiny;              // (nearly) repeated eigenvalue
                    y[i] = -sum / den;
                    if (const T size = std::abs(y[i]); size > large) { // rescale before it can overflow
                        for (std::size_t l = i; l <= j; ++l) y[l] /= size;
                    }
                }
                std::vector<C> x(n, C{});
                T largest{};
                for (std::size_t r = 0; r < n; ++r) {
                    for (std::size_t l = 0; l <= j; ++l) x[r] += basis[r * n + l] * y[l];
                    largest = std::max(largest, std::abs(x[r]));
                }
                T sum{};
                for (auto& e : x) { e /= largest; sum += std::norm(e); }
                for (std::size_t r = 0; r < n; ++r) v[r * n + j] = x[r] / std::sqrt(sum);
            }
        }

    public:
        /// Divides by the largest |entry| (so that squares cannot overflow) and returns it; 1 for a zero matrix.
        template<class T>
        static T normalize(std::vector<T>& a) {
            T scale{};
            for (const T& x : a) scale = std::max(scale, static_cast<T>(functor::abs{}(x)));
            if (scale == T{}) return T{1};
            for (T& x : a) x = static_cast<T>(x / scale);
            return scale;
        }

    private:
        template<class T>
        static void rotate_columns(std::vector<T>& m, std::size_t n, std::size_t p, std::size_t q, T c, T s) {
            for (std::size_t i = 0; i < n; ++i) {
                const T x = m[i * n + p], y = m[i * n + q];
                m[i * n + p] = static_cast<T>(c * x - s * y);
                m[i * n + q] = static_cast<T>(s * x + c * y);
            }
        }

        /// h <- Q^T h Q upper Hessenberg, q <- q Q.
        template<class T>
        static void hessenberg(std::size_t n, std::vector<T>& h, std::vector<T>& q) {
            for (std::size_t k = 0; k + 2 < n; ++k) {
                std::vector<T> v(n - k - 1);
                for (std::size_t i = k + 1; i < n; ++i) v[i - k - 1] = h[i * n + k];
                T beta{};
                if (!householder(v, beta)) continue;
                reflect_left(h.data(), n, v, k + 1, k, n);
                reflect_right(h.data(), n, v, k + 1, 0, n);
                reflect_right(q.data(), n, v, k + 1, 0, n);
                h[(k + 1) * n + k] = beta;
                for (std::size_t i = k + 2; i < n; ++i) h[i * n + k] = T{};
            }
        }

        /// Splits a 2 x 2 block with real eigenvalues into two 1 x 1 blocks; a complex pair stays.
        template<class T>
        static void split_block(std::size_t n, std::vector<T>& h, std::vector<T>& q, std::size_t k) {
            const T b = h[k * n + k + 1], c = h[(k + 1) * n + k], d = h[(k + 1) * n + k + 1];
            const T p = static_cast<T>((h[k * n + k] - d) / (T{1} + T{1}));
            const T disc = static_cast<T>(p * p + b * c);
            if (disc < T{}) return;
            const T root = static_cast<T>(functor::sqrt{}(disc));
            const T x = static_cast<T>(p < T{} ? p - root : p + root);   // lambda - d; (x, c) is its eigenvector
            const T norm = static_cast<T>(functor::sqrt{}(static_cast<T>(x * x + c * c)));
            const T cs = static_cast<T>(x / norm), sn = static_cast<T>(c / norm);
            rotate_columns(h, n, k, k + 1, cs, static_cast<T>(-sn));
            for (std::size_t j = 0; j < n; ++j) {
                const T u = h[k * n + j], w = h[(k + 1) * n + j];
                h[k * n + j] = static_cast<T>(cs * u + sn * w);
                h[(k + 1) * n + j] = static_cast<T>(cs * w - sn * u);
            }
            rotate_columns(q, n, k, k + 1, cs, static_cast<T>(-sn));
            h[(k + 1) * n + k] = T{};
        }

        /// Francis implicit double-shift QR on a Hessenberg h: ends in real Schur form.
        template<class T>
        static bool francis(std::size_t n, std::vector<T>& h, std::vector<T>& q) {
            const T eps = properties::epsilon<T>();
            const auto at = [&](std::size_t r, std::size_t c) -> T& { return h[r * n + c]; };
            const auto size = [](const T& x) { return static_cast<T>(functor::abs{}(x)); };
            std::size_t end = n;                       // the active block ends before `end`
            std::size_t iteration = 0, total = 0;
            while (end > 0) {
                const std::size_t hi = end - 1;
                std::size_t lo = hi;
                while (lo > 0) {
                    T around = static_cast<T>(size(at(lo - 1, lo - 1)) + size(at(lo, lo)));
                    if (around == T{}) around = T{1};
                    if (!(size(at(lo, lo - 1)) > static_cast<T>(eps * around))) { at(lo, lo - 1) = T{}; break; }
                    --lo;
                }
                if (lo == hi) { end -= 1; iteration = 0; continue; }
                if (lo + 1 == hi) { split_block(n, h, q, lo); end -= 2; iteration = 0; continue; }
                if (++total > 40 * n) return false;

                T trace = static_cast<T>(at(hi - 1, hi - 1) + at(hi, hi));
                T det = static_cast<T>(at(hi - 1, hi - 1) * at(hi, hi) - at(hi - 1, hi) * at(hi, hi - 1));
                if (++iteration % 10 == 0) {           // exceptional shift (the constants of LAPACK's dlahqr)
                    const T s = static_cast<T>(size(at(hi, hi - 1)) + size(at(hi - 1, hi - 2)));
                    const T c = static_cast<T>(at(hi, hi) + static_cast<T>(0.75) * s);
                    trace = static_cast<T>(c + c);
                    det = static_cast<T>(c * c + static_cast<T>(0.4375) * s * s);
                }
                // first column of h^2 - trace h + det I
                T x = static_cast<T>(at(lo, lo) * at(lo, lo) + at(lo, lo + 1) * at(lo + 1, lo) - trace * at(lo, lo) + det);
                T y = static_cast<T>(at(lo + 1, lo) * (at(lo, lo) + at(lo + 1, lo + 1) - trace));
                T w = static_cast<T>(at(lo + 1, lo) * at(lo + 2, lo + 1));
                for (std::size_t k = lo; k < hi; ++k) {          // chase the bulge
                    const bool three = k + 2 <= hi;
                    std::vector<T> v = three ? std::vector<T>{x, y, w} : std::vector<T>{x, y};
                    T beta{};
                    if (householder(v, beta)) {
                        reflect_left(h.data(), n, v, k, k > lo ? k - 1 : lo, n);
                        reflect_right(h.data(), n, v, k, 0, std::min(k + 3, hi) + 1);
                        reflect_right(q.data(), n, v, k, 0, n);
                        if (k > lo) {
                            at(k + 1, k - 1) = T{};
                            if (three) at(k + 2, k - 1) = T{};
                        }
                    }
                    if (k + 1 < hi) {
                        x = at(k + 1, k);
                        y = at(k + 2, k);
                        if (k + 3 <= hi) w = at(k + 3, k);
                    }
                }
            }
            return true;
        }
    };
}
