#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include <cognitive/log/report.hpp>
#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image_processing/edge/derivative.hpp>
#include <cognitive_vision/image_processing/feature/hough.hpp>

namespace cognitive::vision::feature {
    namespace {
        constexpr double pi = 3.14159265358979323846;

        void require_positive(double value, const char* what, const char* where) {
            if (!(value > 0.0)) log::raise<log::code::sigma_invalid>(where, what, value);
        }

        /// 1 where the mask is non-zero (NaN counts as 0).
        std::vector<std::uint8_t> edge_bits(const image& edges, const char* where) {
            detail::require_channels(edges, where, 1);
            const auto access = detail::read_pixels(edges);
            const float* src = access.data();
            std::vector<std::uint8_t> bits(edges.size());
            for (std::size_t i = 0; i < bits.size(); ++i) bits[i] = src[i] > 0.0f ? 1 : 0;
            return bits;
        }
    }

    std::vector<hough_line> hough_lines(const image& edges, const hough_line_params& p) {
        require_positive(p.rho_resolution, "rho_resolution", "hough_lines()");
        require_positive(p.theta_resolution, "theta_resolution", "hough_lines()");
        const std::vector<std::uint8_t> bits = edge_bits(edges, "hough_lines()");
        const std::size_t h = edges.height(), w = edges.width();

        const std::size_t n_theta = static_cast<std::size_t>(std::ceil(180.0 / p.theta_resolution));
        const std::ptrdiff_t rho_max = static_cast<std::ptrdiff_t>(std::ceil(std::hypot(double(h), double(w)) / p.rho_resolution));
        const std::size_t n_rho = static_cast<std::size_t>(2 * rho_max + 1);

        std::vector<double> cos_t(n_theta), sin_t(n_theta);
        for (std::size_t t = 0; t < n_theta; ++t) {
            const double angle = static_cast<double>(t) * p.theta_resolution * pi / 180.0;
            cos_t[t] = std::cos(angle);
            sin_t[t] = std::sin(angle);
        }

        std::vector<std::uint32_t> acc(n_theta * n_rho, 0);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                if (!bits[y * w + x]) continue;
                for (std::size_t t = 0; t < n_theta; ++t) {
                    const double rho = static_cast<double>(x) * cos_t[t] + static_cast<double>(y) * sin_t[t];
                    const std::ptrdiff_t r = std::lround(rho / p.rho_resolution) + rho_max;
                    if (r >= 0 && r < static_cast<std::ptrdiff_t>(n_rho)) ++acc[t * n_rho + static_cast<std::size_t>(r)];
                }
            }
        }

        // Peaks: at least `threshold` votes and a maximum of the 3x3 cells around (the first of equal cells wins).
        std::vector<hough_line> lines;
        for (std::size_t t = 0; t < n_theta; ++t) {
            for (std::size_t r = 0; r < n_rho; ++r) {
                const std::uint32_t v = acc[t * n_rho + r];
                if (v == 0 || v < p.threshold) continue;
                bool peak = true;
                for (int dt = -1; dt <= 1 && peak; ++dt) {
                    for (int dr = -1; dr <= 1; ++dr) {
                        if (dt == 0 && dr == 0) continue;
                        const std::ptrdiff_t nt = static_cast<std::ptrdiff_t>(t) + dt, nr = static_cast<std::ptrdiff_t>(r) + dr;
                        if (nt < 0 || nr < 0 || nt >= static_cast<std::ptrdiff_t>(n_theta) || nr >= static_cast<std::ptrdiff_t>(n_rho)) continue;
                        const std::uint32_t n = acc[static_cast<std::size_t>(nt) * n_rho + static_cast<std::size_t>(nr)];
                        const bool earlier = nt < static_cast<std::ptrdiff_t>(t) || (nt == static_cast<std::ptrdiff_t>(t) && nr < static_cast<std::ptrdiff_t>(r));
                        if (n > v || (n == v && earlier)) { peak = false; break; }
                    }
                }
                if (peak) {
                    lines.push_back({static_cast<double>(static_cast<std::ptrdiff_t>(r) - rho_max) * p.rho_resolution,
                                     static_cast<double>(t) * p.theta_resolution, v});
                }
            }
        }
        std::stable_sort(lines.begin(), lines.end(), [](const hough_line& a, const hough_line& b) { return a.votes > b.votes; });
        if (p.max_lines != 0 && lines.size() > p.max_lines) lines.resize(p.max_lines);
        return lines;
    }

    std::vector<line_segment> hough_segments(const image& edges, const hough_segment_params& p) {
        require_positive(p.min_length, "min_length", "hough_segments()");
        if (!(p.max_gap >= 0.0)) log::raise<log::code::sigma_invalid>("hough_segments()", "max_gap (at least 0)", p.max_gap);
        const hough_line_params line_params{p.rho_resolution, p.theta_resolution, p.threshold, 0};
        const std::vector<hough_line> lines = hough_lines(edges, line_params);

        std::vector<std::uint8_t> bits = edge_bits(edges, "hough_segments()");
        const std::ptrdiff_t h = static_cast<std::ptrdiff_t>(edges.height()), w = static_cast<std::ptrdiff_t>(edges.width());
        const double reach = std::hypot(double(h), double(w)) + 1.0;

        std::vector<line_segment> segments;
        for (const hough_line& line : lines) {
            const double angle = line.theta * pi / 180.0;
            const double nx = std::cos(angle), ny = std::sin(angle);   // normal
            const double dx = -ny, dy = nx;                            // direction along the line
            const double ox = line.rho * nx, oy = line.rho * ny;       // the point of the line closest to the origin

            // Edge pixel within one pixel of the line at position t (centre, then either side): its index or -1.
            const auto find = [&](double t) -> std::ptrdiff_t {
                const double cx = ox + t * dx, cy = oy + t * dy;
                for (const double side : {0.0, 1.0, -1.0}) {
                    const std::ptrdiff_t ix = std::lround(cx + side * nx), iy = std::lround(cy + side * ny);
                    if (ix < 0 || iy < 0 || ix >= w || iy >= h) continue;
                    if (bits[static_cast<std::size_t>(iy * w + ix)]) return iy * w + ix;
                }
                return -1;
            };

            struct run { double first = 0, last = 0; std::vector<std::ptrdiff_t> pixels; };
            std::vector<run> runs;
            run current;
            bool open = false;
            const auto close = [&] {
                if (open) runs.push_back(std::move(current));
                current = run{};
                open = false;
            };
            for (double t = -reach; t <= reach; t += 1.0) {
                const std::ptrdiff_t i = find(t);
                if (i < 0) continue;
                if (open && t - current.last > p.max_gap) close();
                if (!open) { current.first = t; open = true; }
                current.last = t;
                if (current.pixels.empty() || current.pixels.back() != i) current.pixels.push_back(i);
            }
            close();

            for (const run& r : runs) {
                const std::ptrdiff_t a = r.pixels.front(), b = r.pixels.back();
                const double x1 = static_cast<double>(a % w), y1 = static_cast<double>(a / w);
                const double x2 = static_cast<double>(b % w), y2 = static_cast<double>(b / w);
                if (std::hypot(x2 - x1, y2 - y1) < p.min_length) continue;
                segments.push_back({x1, y1, x2, y2});
                for (std::ptrdiff_t i : r.pixels) bits[static_cast<std::size_t>(i)] = 0;   // used: a neighbouring line finds nothing here
                if (p.max_segments != 0 && segments.size() >= p.max_segments) return segments;
            }
        }
        return segments;
    }

    std::vector<circle> hough_circles(const image& img, std::size_t min_radius, std::size_t max_radius,
                                      const hough_circle_params& p) {
        if (min_radius < 1 || min_radius > max_radius) {
            log::raise<log::code::radius_range>("hough_circles()", min_radius, max_radius);
        }
        require_positive(p.canny_threshold, "canny_threshold", "hough_circles()");
        if (!(p.vote_ratio > 0.0 && p.vote_ratio <= 1.0)) {
            log::raise<log::code::sigma_invalid>("hough_circles()", "vote_ratio (and at most 1)", p.vote_ratio);
        }

        const image gray = color::to_grayscale(img);
        const image mask = edge::canny(gray, p.canny_threshold / 2.0, p.canny_threshold);
        const image gx = edge::sobel_x(gray, border_mode::replicate);
        const image gy = edge::sobel_y(gray, border_mode::replicate);
        const std::size_t h = gray.height(), w = gray.width();

        // Every edge pixel with the unit vector of its gradient.
        struct vote { double x, y, ux, uy; };
        std::vector<vote> votes;
        {
            const auto m = detail::read_pixels(mask);
            const auto ax = detail::read_pixels(gx);
            const auto ay = detail::read_pixels(gy);
            for (std::size_t y = 0; y < h; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    const std::size_t i = y * w + x;
                    if (!(m.data()[i] > 0.0f)) continue;
                    const double length = std::hypot(double(ax.data()[i]), double(ay.data()[i]));
                    if (!(length > 0.0)) continue;
                    votes.push_back({double(x), double(y), ax.data()[i] / length, ay.data()[i] / length});
                }
            }
        }

        struct candidate { double x, y, radius, score; std::size_t votes; };
        std::vector<candidate> found;
        std::vector<std::uint32_t> acc(h * w), rows(h * w), box(h * w);
        for (std::size_t radius = min_radius; radius <= max_radius; ++radius) {
            std::fill(acc.begin(), acc.end(), 0u);
            const double r = static_cast<double>(radius);
            for (const vote& v : votes) {
                for (const double sign : {1.0, -1.0}) {
                    const std::ptrdiff_t cx = std::lround(v.x + sign * r * v.ux), cy = std::lround(v.y + sign * r * v.uy);
                    if (cx >= 0 && cy >= 0 && cx < static_cast<std::ptrdiff_t>(w) && cy < static_cast<std::ptrdiff_t>(h)) {
                        ++acc[static_cast<std::size_t>(cy) * w + static_cast<std::size_t>(cx)];
                    }
                }
            }
            // 5x5 sums (the votes of one centre scatter over neighbouring cells: the edge pixels are on a pixel grid
            // and Sobel directions are approximate), then local maxima of the sums.
            const auto at = [&](const std::vector<std::uint32_t>& v, std::ptrdiff_t y, std::ptrdiff_t x) -> std::uint32_t {
                return (y < 0 || x < 0 || y >= static_cast<std::ptrdiff_t>(h) || x >= static_cast<std::ptrdiff_t>(w))
                           ? 0u : v[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)];
            };
            for (std::ptrdiff_t y = 0; y < static_cast<std::ptrdiff_t>(h); ++y)
                for (std::ptrdiff_t x = 0; x < static_cast<std::ptrdiff_t>(w); ++x)
                    rows[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] =
                        at(acc, y, x - 2) + at(acc, y, x - 1) + at(acc, y, x) + at(acc, y, x + 1) + at(acc, y, x + 2);
            for (std::ptrdiff_t y = 0; y < static_cast<std::ptrdiff_t>(h); ++y)
                for (std::ptrdiff_t x = 0; x < static_cast<std::ptrdiff_t>(w); ++x)
                    box[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] =
                        at(rows, y - 2, x) + at(rows, y - 1, x) + at(rows, y, x) + at(rows, y + 1, x) + at(rows, y + 2, x);

            const double needed = std::max(3.0, p.vote_ratio * 2.0 * pi * r);
            for (std::size_t y = 0; y < h; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    const std::uint32_t v = box[y * w + x];
                    if (static_cast<double>(v) < needed) continue;
                    bool peak = true;
                    for (int dy = -1; dy <= 1 && peak; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(y) + dy, nx = static_cast<std::ptrdiff_t>(x) + dx;
                            if (ny < 0 || nx < 0 || ny >= static_cast<std::ptrdiff_t>(h) || nx >= static_cast<std::ptrdiff_t>(w)) continue;
                            const std::uint32_t n = box[static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx)];
                            const bool earlier = ny < static_cast<std::ptrdiff_t>(y) || (ny == static_cast<std::ptrdiff_t>(y) && nx < static_cast<std::ptrdiff_t>(x));
                            if (n > v || (n == v && earlier)) { peak = false; break; }
                        }
                    }
                    if (peak) found.push_back({double(x), double(y), r, v / (2.0 * pi * r), v});
                }
            }
        }

        std::stable_sort(found.begin(), found.end(), [](const candidate& a, const candidate& b) { return a.score > b.score; });
        const double merge = p.min_distance > 0.0 ? p.min_distance : static_cast<double>(min_radius);
        std::vector<circle> chosen;
        for (const candidate& c : found) {
            bool distinct = true;
            for (const circle& k : chosen) {
                if (std::hypot(c.x - k.x, c.y - k.y) < merge && std::fabs(c.radius - k.radius) < merge) { distinct = false; break; }
            }
            if (!distinct) continue;
            chosen.push_back({c.x, c.y, c.radius, c.votes});
            if (p.max_circles != 0 && chosen.size() >= p.max_circles) break;
        }
        return chosen;
    }
}
