#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive_vision/image_processing/geometry/matrix.hpp>

namespace cognitive::vision::geometry {
    namespace {
        constexpr double pi = 3.14159265358979323846;

        bool collinear(const point& p, const point& q, const point& r, double scale) {
            const double cross = (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
            return std::fabs(cross) <= 1e-9 * std::max(1.0, scale * scale);
        }

        template<std::size_t N>
        bool degenerate(const std::array<point, N>& pts) {
            double scale = 0.0;
            for (const point& p : pts) scale = std::max({scale, std::fabs(p.x), std::fabs(p.y)});
            for (std::size_t i = 0; i < N; ++i)
                for (std::size_t j = i + 1; j < N; ++j)
                    for (std::size_t k = j + 1; k < N; ++k)
                        if (collinear(pts[i], pts[j], pts[k], scale)) return true;
            return false;
        }
    }

    tensor<double> rotation_matrix(point center, double degrees, double scale) {
        const double angle = degrees * pi / 180.0;
        const double alpha = scale * std::cos(angle), beta = scale * std::sin(angle);
        return tensor<double>({{alpha, beta, (1.0 - alpha) * center.x - beta * center.y},
                               {-beta, alpha, beta * center.x + (1.0 - alpha) * center.y}});
    }

    tensor<double> affine_transform(const std::array<point, 3>& src, const std::array<point, 3>& dst) {
        if (degenerate(src) || degenerate(dst)) log::raise<log::code::points_degenerate>("affine_transform()", 3);
        // [x y 1] * M^T = [u v]  for the three pairs: one 3x3 system with two right-hand sides.
        const tensor<double> a({{src[0].x, src[0].y, 1.0}, {src[1].x, src[1].y, 1.0}, {src[2].x, src[2].y, 1.0}});
        const tensor<double> b({{dst[0].x, dst[0].y}, {dst[1].x, dst[1].y}, {dst[2].x, dst[2].y}});
        return a.solve(b).transpose(0, 1).copy();   // (3,2) -> (2,3)
    }

    tensor<double> perspective_transform(const std::array<point, 4>& src, const std::array<point, 4>& dst) {
        if (degenerate(src) || degenerate(dst)) log::raise<log::code::points_degenerate>("perspective_transform()", 4);
        // Eight unknowns h0..h7 (h8 = 1); every pair gives two equations.
        std::vector<double> rows, rhs;
        rows.reserve(64);
        for (std::size_t i = 0; i < 4; ++i) {
            const double x = src[i].x, y = src[i].y, u = dst[i].x, v = dst[i].y;
            rows.insert(rows.end(), {x, y, 1, 0, 0, 0, -u * x, -u * y});
            rows.insert(rows.end(), {0, 0, 0, x, y, 1, -v * x, -v * y});
            rhs.push_back(u);
            rhs.push_back(v);
        }
        const auto a = tensor<double>::from_flat({8, 8}, std::span<const double>(rows));
        const auto b = tensor<double>::from_flat({8, 1}, std::span<const double>(rhs));
        tensor<double> h = a.solve(b);   // (8,1)
        const double v[9] = {h.at({0, 0}), h.at({1, 0}), h.at({2, 0}), h.at({3, 0}), h.at({4, 0}),
                             h.at({5, 0}), h.at({6, 0}), h.at({7, 0}), 1.0};
        return tensor<double>({{v[0], v[1], v[2]}, {v[3], v[4], v[5]}, {v[6], v[7], v[8]}});
    }
}
