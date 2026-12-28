// The OpenCL image operations against the CPU ones. Skips when there is no device.
#include <cognitive_vision/cognitive_vision.hpp>
#include <cognitive_vision/opencl/batch.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

#include "check.hpp"
namespace v = cognitive::vision;

namespace {
    bool close(const v::cl_image& got_cl, const v::image& want, float tolerance) {
        const v::image got = got_cl.download();
        if (got.height() != want.height() || got.width() != want.width() || got.channels() != want.channels()) return false;
        for (std::size_t y = 0; y < want.height(); ++y)
            for (std::size_t x = 0; x < want.width(); ++x)
                for (std::size_t k = 0; k < want.channels(); ++k) {
                    const float a = got.at(y, x, k), b = want.at(y, x, k);
                    if (!(std::fabs(a - b) <= tolerance * (1.0f + std::fabs(b)))) return false;
                }
        return true;
    }

    v::image noise(std::size_t h, std::size_t w, std::size_t c) {
        std::vector<std::uint8_t> s(h * w * c);
        std::uint32_t state = 12345;
        for (auto& x : s) { state = state * 1664525u + 1013904223u; x = static_cast<std::uint8_t>(state >> 24); }
        return v::image::from_u8(s, h, w, c);
    }

    template<class F> bool throws(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }

    // The device call fails exactly as the CPU call does (same message).
    template<class F> std::string error_of(F f) {
        try { f(); } catch (const std::exception& e) { return e.what(); }
        return {};
    }
    template<class F, class G> bool same_error(F cpu, G device) {
        const std::string a = error_of(cpu), b = error_of(device);
        if (!a.empty() && a == b) return true;
        std::fprintf(stderr, "cpu: [%s]\ndevice: [%s]\n", a.c_str(), b.c_str());
        return false;
    }

    void test_geometry_and_masks() {
        namespace geo = v::geometry;
        namespace seg = v::segmentation;
        namespace edg = v::edge;
        const v::border_mode borders[] = {v::border_mode::constant, v::border_mode::replicate,
                                          v::border_mode::reflect};
        const geo::interpolation methods[] = {geo::interpolation::nearest, geo::interpolation::bilinear,
                                              geo::interpolation::bicubic};
        for (const auto& [h, w] : {std::pair<std::size_t, std::size_t>{17, 23}, {1, 5}, {4, 1}, {2, 3}, {64, 48}}) {
            for (const std::size_t c : {1u, 3u, 4u}) {
                const v::image a = noise(h, w, c);
                const v::cl_image g(a);
                for (const auto b : borders) {
                    CHECK(close(v::pad(g, 2, 7, 1, 9, b, 3.f), v::pad(a, 2, 7, 1, 9, b, 3.f), 0.0f));
                    CHECK(close(v::pad(g, 4, b), v::pad(a, 4, b), 0.0f));
                }
                CHECK(close(v::pad(g, 0), a, 0.0f));
                CHECK(close(geo::crop(g, 0, 0, h, w), a, 0.0f));
                CHECK(close(geo::crop(g, h / 2, w / 3, h - h / 2, w - w / 3),
                            geo::crop(a, h / 2, w / 3, h - h / 2, w - w / 3), 0.0f));
                CHECK(close(geo::flip_horizontal(g), geo::flip_horizontal(a), 0.0f));
                CHECK(close(geo::flip_vertical(g), geo::flip_vertical(a), 0.0f));
                for (const int q : {-5, -1, 0, 1, 2, 3, 4, 7}) {
                    CHECK(close(geo::rotate90(g, q), geo::rotate90(a, q), 0.0f));
                }
                for (const auto m : methods) {
                    for (const auto b : borders) {
                        CHECK(close(geo::translate(g, 1.5, -2.25, m, b, 8.f), geo::translate(a, 1.5, -2.25, m, b, 8.f), 1e-4f));
                        for (const bool expand : {false, true}) {
                            CHECK(close(geo::rotate(g, 33.0, expand, m, b, 8.f),
                                        geo::rotate(a, 33.0, expand, m, b, 8.f), 1e-4f));
                        }
                    }
                }
                const std::vector<float> lo(c, 40.f), hi(c, 200.f);
                CHECK(close(seg::in_range(g, lo, hi), seg::in_range(a, lo, hi), 0.0f));
                const v::image mask = seg::in_range(a, std::vector<float>(c, 0.f), std::vector<float>(c, 128.f));
                const v::cl_image gmask(mask);
                CHECK(close(seg::apply_mask(g, gmask), seg::apply_mask(a, mask), 0.0f));
                const v::image soft = noise(h, w, c);   // many channels, values outside [0, 1]
                CHECK(close(seg::apply_mask(g, v::cl_image(soft)), seg::apply_mask(a, soft), 0.0f));
                const v::image gx = edg::sobel_x(a), gy = edg::sobel_y(a);
                CHECK(close(edg::gradient_direction(v::cl_image(gx), v::cl_image(gy)), edg::gradient_direction(gx, gy), 1e-5f));
            }
            const v::image a = noise(h, w, 3);
            const v::cl_image g(a);
            for (const seg::hsv_range r : {seg::hsv_range{}, seg::hsv_range{340.f, 20.f, 0.2f, 1.f, 0.1f, 0.9f},
                                           seg::hsv_range{60.f, 200.f, 0.f, 0.5f, 0.5f, 1.f}}) {
                CHECK(close(seg::segment_hsv(g, r), seg::segment_hsv(a, r), 0.0f));
            }
        }

        // every 8-bit colour of a coarse grid, with range limits that pixels hit exactly
        {
            std::vector<std::uint8_t> s;
            for (int r = 0; r < 256; r += 15)
                for (int gr = 0; gr < 256; gr += 15)
                    for (int b = 0; b < 256; b += 15)
                        for (const int x : {r, gr, b}) s.push_back(static_cast<std::uint8_t>(x));
            const v::image a = v::image::from_u8(s, 1, s.size() / 3, 3);
            const seg::hsv_range r{60.f, 240.f, 0.5f, 1.f, 0.2f, 1.f};
            CHECK(close(seg::segment_hsv(v::cl_image(a), r), seg::segment_hsv(a, r), 0.0f));
        }

        const v::image a = noise(6, 8, 3), gray = noise(6, 8, 1), two = noise(6, 8, 2), small = noise(5, 8, 1);
        const v::cl_image g(a), ggray(gray), gtwo(two), gsmall(small);
        CHECK(same_error([&] { geo::crop(a, 0, 0, 0, 1); }, [&] { geo::crop(g, 0, 0, 0, 1); }));
        CHECK(same_error([&] { geo::crop(a, 5, 0, 2, 1); }, [&] { geo::crop(g, 5, 0, 2, 1); }));
        CHECK(same_error([&] { geo::crop(a, 0, 9, 1, 1); }, [&] { geo::crop(g, 0, 9, 1, 1); }));
        CHECK(same_error([&] { seg::in_range(a, {0.f}, {1.f}); }, [&] { seg::in_range(g, {0.f}, {1.f}); }));
        CHECK(same_error([&] { seg::in_range(a, {0, 5, 0}, {1, 4, 1}); }, [&] { seg::in_range(g, {0, 5, 0}, {1, 4, 1}); }));
        CHECK(same_error([&] { seg::segment_hsv(gray, {}); }, [&] { seg::segment_hsv(ggray, {}); }));
        CHECK(same_error([&] { seg::apply_mask(a, small); }, [&] { seg::apply_mask(g, gsmall); }));
        CHECK(same_error([&] { seg::apply_mask(a, two); }, [&] { seg::apply_mask(g, gtwo); }));
        CHECK(same_error([&] { edg::gradient_direction(gray, small); }, [&] { edg::gradient_direction(ggray, gsmall); }));
        CHECK(same_error([&] { edg::gradient_direction(a, gray); }, [&] { edg::gradient_direction(g, ggray); }));
    }

    // Members give what the CPU members give; in-place forms write into the pixels every handle shares.
    void test_members_and_inplace() {
        namespace geo = v::geometry;
        const v::image a = noise(19, 27, 3), gray = a.to_grayscale(), mask = gray.threshold(100.0);
        const v::cl_image g(a), ggray(gray), gmask(mask);
        const cognitive::tensor<float> k2({{1.f, 0.f, -1.f}, {2.f, .5f, -2.f}, {1.f, 3.f, -1.f}});
        const cognitive::tensor<float> kx({.1f, .2f, .3f}), ky({1.f, -2.f, 3.f});
        const cognitive::tensor<double> affine({{0.9, 0.2, 1.5}, {-0.1, 1.1, -0.7}});
        const cognitive::tensor<double> persp({{1.0, 0.1, 0.5}, {0.05, 0.9, 1.0}, {0.001, 0.002, 1.0}});
        const v::segmentation::hsv_range range{20.f, 300.f, 0.1f, 1.f, 0.1f, 1.f};
        const std::vector<float> lo{10, 20, 30}, hi{200, 210, 220};

#define SAME(call, tol) CHECK(close(g.call, a.call, tol))
        SAME(clone(), 0.0f);
        SAME(pad(1, 2, 3, 4, v::border_mode::reflect), 0.0f);
        SAME(pad(2), 0.0f);
        SAME(to_grayscale(), 1e-4f);
        SAME(rgb_to_hsv(), 1e-4f);
        SAME(rgb_to_hsv().hsv_to_rgb(), 1e-3f);
        SAME(invert(), 0.0f);
        SAME(adjust_brightness_contrast(1.3f, 4.f), 1e-4f);
        SAME(clamp_pixels(20.f, 99.f), 0.0f);
        SAME(resize(11, 40), 1e-4f);
        SAME(scale(0.5, 2.0), 1e-4f);
        SAME(scale(1.7), 1e-4f);
        SAME(rotate(12.0, true), 1e-4f);
        SAME(rotate90(), 0.0f);
        SAME(translate(2.5, -1.0), 1e-4f);
        SAME(flip_horizontal(), 0.0f);
        SAME(flip_vertical(), 0.0f);
        SAME(crop(2, 3, 10, 11), 0.0f);
        SAME(warp_affine(affine, 9, 14), 1e-4f);
        SAME(warp_perspective(persp, 9, 14), 1e-4f);
        SAME(filter_2d(k2), 1e-4f);
        SAME(filter_separable(kx, ky), 1e-4f);
        SAME(box_blur(3), 1e-4f);
        SAME(gaussian_blur(5, 1.1), 1e-4f);
        SAME(median_blur(3), 0.0f);
        SAME(bilateral_filter(), 1e-3f);
        SAME(sobel_x(), 1e-4f);
        SAME(sobel_y(), 1e-4f);
        SAME(scharr_x(), 1e-4f);
        SAME(scharr_y(), 1e-4f);
        SAME(sobel(), 1e-4f);
        SAME(scharr(), 1e-4f);
        SAME(laplacian(), 1e-4f);
        SAME(laplacian(v::edge::laplacian_kernel::eight_neighbour), 1e-4f);
        SAME(laplacian_of_gaussian(), 1e-2f);
        SAME(threshold(90.0), 0.0f);
        SAME(in_range(lo, hi), 0.0f);
        SAME(segment_hsv(range), 0.0f);
        CHECK(close(g.apply_mask(gmask), a.apply_mask(mask), 0.0f));
        SAME(erode(), 0.0f);
        SAME(dilate(5), 0.0f);
        SAME(morphology_open(), 0.0f);
        SAME(morphology_close(), 0.0f);
#undef SAME
        CHECK(ggray.otsu_threshold() == gray.otsu_threshold());

#define INPLACE(call, tol)                                                                      \
        do {                                                                                    \
            v::image want = a.clone();                                                          \
            v::cl_image got = g.clone();                                                        \
            const v::cl_image alias = got;                                                      \
            want.call;                                                                          \
            CHECK(&got.call == &got);                                                           \
            CHECK(close(got, want, tol));                                                       \
            CHECK(close(alias, want, tol));                                                     \
            CHECK(close(g, a, 0.0f)); /* a clone does not touch its source */                   \
        } while (0)
        INPLACE(rgb_to_hsv_inplace(), 1e-4f);
        INPLACE(hsv_to_rgb_inplace(), 1e-3f);
        INPLACE(invert_inplace(), 0.0f);
        INPLACE(adjust_brightness_contrast_inplace(1.3f, 4.f), 1e-4f);
        INPLACE(clamp_pixels_inplace(20.f, 99.f), 0.0f);
        INPLACE(rotate_inplace(31.0), 1e-4f);
        INPLACE(translate_inplace(2.5, -1.0), 1e-4f);
        INPLACE(flip_horizontal_inplace(), 0.0f);
        INPLACE(flip_vertical_inplace(), 0.0f);
        INPLACE(filter_2d_inplace(k2), 1e-4f);
        INPLACE(filter_separable_inplace(kx, ky), 1e-4f);
        INPLACE(box_blur_inplace(3), 1e-4f);
        INPLACE(gaussian_blur_inplace(5, 1.1), 1e-4f);
        INPLACE(median_blur_inplace(3), 0.0f);
        INPLACE(median_blur_inplace(1), 0.0f);
        INPLACE(bilateral_filter_inplace(), 1e-3f);
        INPLACE(sobel_x_inplace(), 1e-4f);
        INPLACE(sobel_y_inplace(), 1e-4f);
        INPLACE(scharr_x_inplace(), 1e-4f);
        INPLACE(scharr_y_inplace(), 1e-4f);
        INPLACE(sobel_inplace(), 1e-4f);
        INPLACE(scharr_inplace(), 1e-4f);
        INPLACE(laplacian_inplace(), 1e-4f);
        INPLACE(laplacian_inplace(v::edge::laplacian_kernel::eight_neighbour), 1e-4f);
        INPLACE(laplacian_of_gaussian_inplace(), 1e-2f);
        INPLACE(threshold_inplace(90.0, 200.0, v::segmentation::threshold_type::to_zero), 0.0f);
        INPLACE(erode_inplace(3, 2), 0.0f);
        INPLACE(dilate_inplace(), 0.0f);
        INPLACE(morphology_open_inplace(), 0.0f);
        INPLACE(morphology_close_inplace(), 0.0f);
#undef INPLACE
        {
            v::image want = a.clone();
            v::cl_image got = g.clone();
            want.apply_mask_inplace(mask);
            got.apply_mask_inplace(gmask);
            CHECK(close(got, want, 0.0f));
        }

        v::image host = a.clone();
        v::cl_image dev = g.clone();
        CHECK(same_error([&] { host.clamp_pixels_inplace(5.f, 1.f); }, [&] { dev.clamp_pixels_inplace(5.f, 1.f); }));
        CHECK(same_error([&] { host.clamp_pixels(5.f, 1.f); }, [&] { dev.clamp_pixels(5.f, 1.f); }));
        CHECK(same_error([&] { host.box_blur_inplace(2); }, [&] { dev.box_blur_inplace(2); }));
        CHECK(same_error([&] { host.apply_mask_inplace(noise(3, 3, 1)); },
                         [&] { dev.apply_mask_inplace(v::cl_image(noise(3, 3, 1))); }));
        CHECK(close(dev, host, 0.0f));   // failed calls changed nothing
    }

    // Shapes with edges, corners, lines and circles, plus noise.
    v::image scene(std::size_t h, std::size_t w, std::size_t c, bool noisy) {
        v::image out(h, w, c);
        const v::image n = noise(h, w, c);
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                const double d1 = std::hypot(double(x) - 0.3 * w, double(y) - 0.35 * h);
                const double d2 = std::hypot(double(x) - 0.72 * w, double(y) - 0.68 * h);
                const bool box = x > w / 2 && x < w - 6 && y > 5 && y < h / 3;
                const bool line = y + x / 3 == h - 12 || x == w / 5;
                const float base = d1 < 12 ? 220.f : d2 < 9 ? 180.f : box ? 140.f : line ? 255.f : 20.f;
                for (std::size_t k = 0; k < c; ++k) {
                    out.data()(y, x, k) = noisy ? base * 0.8f + n.at(y, x, k) * 0.2f : base - static_cast<float>(5 * k);
                }
            }
        }
        return out;
    }

    template<class T, class F> bool same_list(const std::vector<T>& a, const std::vector<T>& b, F equal, const char* what) {
        if (a.size() != b.size()) {
            std::fprintf(stderr, "%s: cpu %zu, device %zu\n", what, a.size(), b.size());
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) if (!equal(a[i], b[i])) return false;
        return true;
    }

    void test_features(std::size_t& found) {
        namespace edg = v::edge;
        namespace ft = v::feature;
        namespace seg = v::segmentation;
        const auto corner_eq = [](const ft::corner& a, const ft::corner& b) {
            return a.x == b.x && a.y == b.y && a.response == b.response;
        };
        const auto line_eq = [](const ft::hough_line& a, const ft::hough_line& b) {
            return a.rho == b.rho && a.theta == b.theta && a.votes == b.votes;
        };
        const auto segment_eq = [](const ft::line_segment& a, const ft::line_segment& b) {
            return a.x1 == b.x1 && a.y1 == b.y1 && a.x2 == b.x2 && a.y2 == b.y2;
        };
        const auto circle_eq = [](const ft::circle& a, const ft::circle& b) {
            return a.x == b.x && a.y == b.y && a.radius == b.radius && a.votes == b.votes;
        };
        std::vector<v::image> pictures;
        for (const bool noisy : {false, true}) {
            pictures.push_back(scene(61, 83, 1, noisy));
            pictures.push_back(scene(61, 83, 3, noisy));
        }
        pictures.push_back(noise(40, 31, 1));
        pictures.push_back(noise(1, 9, 3));
        pictures.push_back(noise(9, 1, 1));
        pictures.push_back(noise(3, 3, 4));
        for (const v::image& a : pictures) {
            const v::cl_image g(a);
            for (const bool l2 : {false, true}) {
                CHECK(close(edg::canny(g, 60, 180, l2), edg::canny(a, 60, 180, l2), 0.0f));
                CHECK(close(edg::canny(g, 0, 0, l2), edg::canny(a, 0, 0, l2), 0.0f));
            }
            const bool large = a.height() >= 5 && a.width() >= 5;
            const std::size_t block = large ? 5 : 1;
            for (const auto b : {v::border_mode::constant, v::border_mode::reflect}) {
                CHECK(close(ft::harris_response(g, block, 0.05, b), ft::harris_response(a, block, 0.05, b), 1e-6f));
                CHECK(close(ft::shi_tomasi_response(g, block, b), ft::shi_tomasi_response(a, block, b), 1e-6f));
            }
            ft::corner_params cp;
            cp.block_size = block;
            cp.quality_level = 0.05;
            CHECK(same_list(ft::harris_corners(a, cp), ft::harris_corners(g, cp), corner_eq, "harris"));
            CHECK(same_list(ft::shi_tomasi_corners(a, cp), ft::shi_tomasi_corners(g, cp), corner_eq, "shi_tomasi"));
            found += ft::harris_corners(g, cp).size();

            const v::image edges = edg::canny(a, 60, 180);
            const v::cl_image gedges(edges);
            for (const double theta : {1.0, 0.7}) {
                ft::hough_line_params lp;
                lp.theta_resolution = theta;
                lp.threshold = 12;
                CHECK(same_list(ft::hough_lines(edges, lp), ft::hough_lines(gedges, lp), line_eq, "lines"));
                found += ft::hough_lines(gedges, lp).size();
            }
            ft::hough_segment_params sp;
            sp.threshold = 12;
            sp.min_length = 8;
            sp.max_gap = 3;
            CHECK(same_list(ft::hough_segments(edges, sp), ft::hough_segments(gedges, sp), segment_eq, "segments"));
            found += ft::hough_segments(gedges, sp).size();
            ft::hough_circle_params hp;
            hp.vote_ratio = 0.35;
            CHECK(same_list(ft::hough_circles(a, 6, 14, hp), ft::hough_circles(g, 6, 14, hp), circle_eq, "circles"));
            found += ft::hough_circles(g, 6, 14, hp).size();

            for (const std::size_t k : {1u, 4u, 7u}) {
                for (const std::uint32_t seed : {0u, 5u}) {
                    const auto want = seg::kmeans_segment(a, k, 8, seed);
                    const auto got = seg::kmeans_segment(g, k, 8, seed);
                    CHECK(close(got.segmented, want.segmented, 0.0f));
                    CHECK(got.centers.shape() == want.centers.shape());
                    CHECK(got.labels.shape() == want.labels.shape());
                    bool same = got.labels.shape() == want.labels.shape() && got.centers.shape() == want.centers.shape();
                    if (same) {
                        for (std::size_t y = 0; y < a.height(); ++y)
                            for (std::size_t x = 0; x < a.width(); ++x) same = same && got.labels.at({y, x}) == want.labels.at({y, x});
                        for (std::size_t i = 0; i < want.centers.shape()[0]; ++i)
                            for (std::size_t j = 0; j < want.centers.shape()[1]; ++j)
                                same = same && got.centers.at({i, j}) == want.centers.at({i, j});
                    }
                    CHECK(same);
                }
            }
        }

        const v::image a = scene(40, 50, 3, true), one = a.to_grayscale();
        const v::cl_image g(a), gone(one);
        CHECK(close(g.canny(50, 150), a.canny(50, 150), 0.0f));
        CHECK(close(g.harris_response(), a.harris_response(), 1e-6f));
        CHECK(close(g.shi_tomasi_response(), a.shi_tomasi_response(), 1e-6f));
        CHECK(g.harris_corners().size() == a.harris_corners().size());
        CHECK(g.shi_tomasi_corners().size() == a.shi_tomasi_corners().size());
        CHECK(gone.hough_lines().size() == one.hough_lines().size());
        CHECK(gone.hough_segments().size() == one.hough_segments().size());
        CHECK(g.hough_circles(5, 9).size() == a.hough_circles(5, 9).size());

        CHECK(same_error([&] { edg::canny(a, -1, 5); }, [&] { edg::canny(g, -1, 5); }));
        CHECK(same_error([&] { edg::canny(a, 9, 5); }, [&] { edg::canny(g, 9, 5); }));
        CHECK(same_error([&] { ft::harris_response(a, 3, -0.1); }, [&] { ft::harris_response(g, 3, -0.1); }));
        CHECK(same_error([&] { ft::harris_response(a, 2); }, [&] { ft::harris_response(g, 2); }));
        CHECK(same_error([&] { ft::shi_tomasi_response(a, 0); }, [&] { ft::shi_tomasi_response(g, 0); }));
        ft::corner_params bad;
        bad.quality_level = 2.0;
        CHECK(same_error([&] { ft::harris_corners(a, bad); }, [&] { ft::harris_corners(g, bad); }));
        ft::hough_line_params lp;
        CHECK(same_error([&] { ft::hough_lines(a, lp); }, [&] { ft::hough_lines(g, lp); }));
        lp.rho_resolution = 0;
        CHECK(same_error([&] { ft::hough_lines(one, lp); }, [&] { ft::hough_lines(gone, lp); }));
        ft::hough_segment_params sp;
        sp.max_gap = -1;
        CHECK(same_error([&] { ft::hough_segments(one, sp); }, [&] { ft::hough_segments(gone, sp); }));
        CHECK(same_error([&] { ft::hough_circles(a, 5, 4); }, [&] { ft::hough_circles(g, 5, 4); }));
        ft::hough_circle_params hp;
        hp.vote_ratio = 0;
        CHECK(same_error([&] { ft::hough_circles(a, 5, 9, hp); }, [&] { ft::hough_circles(g, 5, 9, hp); }));
        CHECK(same_error([&] { seg::kmeans_segment(a, 0); }, [&] { seg::kmeans_segment(g, 0); }));
        CHECK(same_error([&] { seg::kmeans_segment(a, 2, 0); }, [&] { seg::kmeans_segment(g, 2, 0); }));
    }

    // The filters with more than one kernel behind them: every path, with and without local tiles.
    void test_filter_paths() {
        namespace flt = v::filter;
        namespace seg = v::segmentation;
        const cognitive::tensor<float> k3({{1.f, 0.f, -1.f}, {2.f, .5f, -2.f}, {1.f, 3.f, -1.f}});
        const std::vector<float> column{.1f, .2f, .4f, .2f, .1f};
        const auto k5x1 = cognitive::tensor<float>::from_flat({5, 1}, std::span<const float>(column));
        for (const char* tiled : {"0", "1"}) {
            setenv("COGNITIVE_VISION_OPENCL_TILED", tiled, 1);
            for (const auto& [h, w] : {std::pair<std::size_t, std::size_t>{33, 47}, {16, 16}, {1, 19}, {19, 1}, {3, 4}}) {
                for (const std::size_t c : {1u, 3u}) {
                    v::image a = noise(h, w, c);
                    a.data()(0, 0, 0) = -3.5f;   // the median orders negative values and fractions too
                    a.data()(h - 1, w - 1, 0) = 300.25f;
                    const v::cl_image g(a);
                    for (const std::size_t k : {3u, 5u, 7u, 9u, 15u, 17u, 31u}) {
                        CHECK(close(flt::median_blur(g, k), flt::median_blur(a, k), 0.0f));
                    }
                    for (const auto b : {v::border_mode::constant, v::border_mode::replicate, v::border_mode::reflect}) {
                        CHECK(close(flt::filter_2d(g, k3, b, 7.f), flt::filter_2d(a, k3, b, 7.f), 1e-4f));
                        CHECK(close(flt::filter_2d(g, k5x1, b, 7.f), flt::filter_2d(a, k5x1, b, 7.f), 1e-4f));
                        CHECK(close(flt::bilateral_filter(g, 7, 40., 2., b), flt::bilateral_filter(a, 7, 40., 2., b), 1e-3f));
                    }
                }
            }
            // a window too large for a tile in local memory falls back to the plain kernel
            const v::image a = noise(12, 12, 1);
            CHECK(close(flt::median_blur(v::cl_image(a), 801), flt::median_blur(a, 801), 0.0f));
        }
        unsetenv("COGNITIVE_VISION_OPENCL_TILED");

        for (const auto& [h, w] : {std::pair<std::size_t, std::size_t>{1, 1}, {1, 7}, {57, 91}, {300, 401}}) {
            v::image a = noise(h, w, 1);
            a.data()(0, 0, 0) = -40.f;
            if (w > 3) {
                a.data()(0, 1, 0) = 1000.f;
                a.data()(0, 2, 0) = 2.5f;    // ties round to even, as on the CPU
                a.data()(0, 3, 0) = std::nanf("");
            }
            CHECK(seg::otsu_threshold(v::cl_image(a)) == seg::otsu_threshold(a));
        }
        const v::image flat = v::image::full(5, 5, 1, 77.f);
        CHECK(seg::otsu_threshold(v::cl_image(flat)) == seg::otsu_threshold(flat));
        const v::image rgb = noise(4, 4, 3);
        CHECK(same_error([&] { seg::otsu_threshold(rgb); }, [&] { seg::otsu_threshold(v::cl_image(rgb)); }));
        CHECK(same_error([&] { flt::median_blur(rgb, 4); }, [&] { flt::median_blur(v::cl_image(rgb), 4); }));
    }

    void test_batch_and_frames() {
        namespace vid = v::video;
        namespace seg = v::segmentation;
        for (const std::size_t n : {1u, 4u}) {
            std::vector<v::image> pictures;
            for (std::size_t i = 0; i < n; ++i) pictures.push_back(scene(21, 34, 3, true).translate(double(i) * 2, 0.0));
            const v::cl_image_batch batch(pictures);
            CHECK(batch.count() == n && batch.height() == 21 && batch.width() == 34 && batch.channels() == 3);

            const auto each = [&](const v::cl_image_batch& got, auto&& cpu, float tol) {
                const std::vector<v::image> out = got.download();
                CHECK(out.size() == n);
                for (std::size_t i = 0; i < n && i < out.size(); ++i) {
                    CHECK(close(v::cl_image(out[i]), cpu(pictures[i]), tol));
                }
            };
            using im = const v::image&;
            each(batch, [](im p) { return p.clone(); }, 0.0f);
            each(batch.to_grayscale(), [](im p) { return p.to_grayscale(); }, 1e-4f);
            each(batch.to_grayscale().gray_to_rgb(), [](im p) { return p.to_grayscale().gray_to_rgb(); }, 1e-4f);
            each(batch.rgb_to_hsv(), [](im p) { return p.rgb_to_hsv(); }, 1e-4f);
            each(batch.rgb_to_hsv().hsv_to_rgb(), [](im p) { return p.rgb_to_hsv().hsv_to_rgb(); }, 1e-3f);
            each(batch.invert(), [](im p) { return p.invert(); }, 0.0f);
            each(batch.adjust_brightness_contrast(1.2f, 3.f), [](im p) { return p.adjust_brightness_contrast(1.2f, 3.f); }, 1e-4f);
            each(batch.clamp_pixels(30.f, 90.f), [](im p) { return p.clamp_pixels(30.f, 90.f); }, 0.0f);
            each(batch.threshold(100.0), [](im p) { return p.threshold(100.0); }, 0.0f);
            each(batch.in_range({0, 0, 0}, {99, 150, 200}), [](im p) { return p.in_range({0, 0, 0}, {99, 150, 200}); }, 0.0f);
            each(batch.segment_hsv({}), [](im p) { return p.segment_hsv({}); }, 0.0f);
            // neighbourhoods: borders of each picture, results may change size
            each(batch.map([](const v::cl_image& p) { return p.box_blur(5); }), [](im p) { return p.box_blur(5); }, 1e-4f);
            each(batch.map([](const v::cl_image& p) { return p.resize(9, 50); }), [](im p) { return p.resize(9, 50); }, 1e-4f);
            CHECK(close(batch.at(n - 1), pictures[n - 1], 0.0f));
            CHECK(close(batch.invert().at(0), pictures[0].invert(), 0.0f));
            CHECK(close(batch.at(0), pictures[0], 0.0f));   // operations do not touch their source

            v::cl_image_batch changed(pictures);
            changed.set(n - 1, batch.at(0).invert());
            CHECK(close(changed.at(n - 1), pictures[0].invert(), 0.0f));
            CHECK(throws([&] { batch.at(n); }));
            CHECK(throws([&] { changed.set(n, batch.at(0)); }));
            CHECK(throws([&] { changed.set(0, batch.at(0).to_grayscale()); }));

            // video frames: bytes to the device and back
            std::vector<vid::video_frame> frames;
            for (const v::image& p : pictures) frames.push_back(vid::video_frame::from_image(p));
            each(v::cl_image_batch(frames), [](im p) { return vid::video_frame::from_image(p).to_image(); }, 0.0f);
        }
        CHECK(throws([&] { v::cl_image_batch(std::vector<v::image>{}); }));
        CHECK(throws([&] { v::cl_image_batch(std::vector<v::image>{noise(3, 3, 1), noise(3, 4, 1)}); }));
        CHECK(throws([&] { v::cl_image_batch(std::vector<v::image>{noise(3, 3, 1), noise(3, 3, 3)}); }));

        v::cl_frame_uploader uploader;
        for (const std::size_t c : {1u, 3u, 4u}) {
            v::image a = noise(13, 17, c);
            a.data()(0, 0, 0) = -9.f;
            a.data()(0, 1, 0) = 300.f;
            a.data()(0, 2, 0) = 2.5f;
            a.data()(0, 3, 0) = 3.5f;
            a.data()(0, 4, 0) = std::nanf("");
            const vid::video_frame want = vid::video_frame::from_image(a, 7, 1.5, true);
            const vid::video_frame got = v::download_frame(v::cl_image(a), 7, 1.5, true);
            CHECK(got.format() == want.format() && got.index() == 7 && got.timestamp_seconds() == 1.5 && got.is_key_frame());
            CHECK(std::equal(got.data().begin(), got.data().end(), want.data().begin(), want.data().end()));
            v::cl_image gpu = uploader.upload(want);
            CHECK(close(gpu, want.to_image(), 0.0f));
            const v::cl_image alias = gpu;
            const vid::video_frame other = vid::video_frame::from_image(a.invert());
            uploader.upload(other, gpu);
            CHECK(close(alias, other.to_image(), 0.0f));
            CHECK(close(v::upload_frame(want), want.to_image(), 0.0f));
            v::cl_image wrong = v::cl_image(noise(2, 2, 1));
            CHECK(throws([&] { uploader.upload(want, wrong); }));
        }
        const v::image two = noise(3, 3, 2);
        CHECK(same_error([&] { vid::video_frame::from_image(two); }, [&] { v::download_frame(v::cl_image(two)); }));
    }

    // Large pictures: sizes that do not divide into the tiles or work groups, more than 2^20 pixels, and very
    // long rows and columns. COGNITIVE_VISION_TEST_SIZE=WxH runs the same comparisons at another size.
    void test_large_images() {
        namespace flt = v::filter;
        namespace ft = v::feature;
        namespace geo = v::geometry;
        namespace seg = v::segmentation;
        std::size_t w = 1283, h = 1021;
        if (const char* size = std::getenv("COGNITIVE_VISION_TEST_SIZE")) {
            std::size_t sw = 0, sh = 0;
            if (std::sscanf(size, "%zux%zu", &sw, &sh) == 2 && sw >= 32 && sh >= 32) { w = sw; h = sh; }
        }
        const v::image a = scene(h, w, 3, true), gray = a.to_grayscale();
        const v::cl_image g(a), ggray(gray);
        CHECK(close(g.to_grayscale(), gray, 1e-4f));
        CHECK(close(g.rgb_to_hsv(), a.rgb_to_hsv(), 1e-4f));
        CHECK(close(geo::resize(g, h / 2 + 1, w / 3 + 1), geo::resize(a, h / 2 + 1, w / 3 + 1), 1e-4f));
        CHECK(close(geo::rotate(g, 17.0), geo::rotate(a, 17.0), 1e-4f));
        CHECK(close(v::pad(g, 31, v::border_mode::reflect), v::pad(a, 31, v::border_mode::reflect), 0.0f));
        CHECK(close(flt::gaussian_blur(g, 9, 2.0), flt::gaussian_blur(a, 9, 2.0), 1e-4f));
        const cognitive::tensor<float> k3({{1.f, 0.f, -1.f}, {2.f, .5f, -2.f}, {1.f, 3.f, -1.f}});
        CHECK(close(flt::filter_2d(g, k3), flt::filter_2d(a, k3), 1e-4f));
        CHECK(close(flt::median_blur(g, 5), flt::median_blur(a, 5), 0.0f));
        CHECK(close(flt::bilateral_filter(g, 5, 40., 2.), flt::bilateral_filter(a, 5, 40., 2.), 1e-3f));
        CHECK(seg::otsu_threshold(ggray) == seg::otsu_threshold(gray));
        CHECK(close(ggray.canny(60, 180), gray.canny(60, 180), 0.0f));
        const auto corners = gray.harris_corners(), device_corners = ggray.harris_corners();
        CHECK(same_list(corners, device_corners, [](const ft::corner& p, const ft::corner& q) {
            return p.x == q.x && p.y == q.y && p.response == q.response;
        }, "harris"));
        const v::image edges = scene(h, w, 1, false).canny(60, 180);
        ft::hough_line_params lp;
        lp.threshold = std::min(w, h) / 4;
        CHECK(same_list(edges.hough_lines(lp), v::cl_image(edges).hough_lines(lp),
                        [](const ft::hough_line& p, const ft::hough_line& q) {
                            return p.rho == q.rho && p.theta == q.theta && p.votes == q.votes;
                        }, "lines"));
        const auto want = seg::kmeans_segment(a, 3, 3);
        CHECK(close(seg::kmeans_segment(g, 3, 3).segmented, want.segmented, 0.0f));
        const std::vector<v::image> pictures(3, a);
        const std::vector<v::image> inverted = v::cl_image_batch(pictures).invert().download();
        CHECK(inverted.size() == 3 && close(v::cl_image(inverted.back()), a.invert(), 0.0f));
        const v::video::video_frame frame = v::video::video_frame::from_image(a);
        CHECK(close(v::upload_frame(frame), frame.to_image(), 0.0f));

        for (const auto& [lh, lw] : {std::pair<std::size_t, std::size_t>{1, 100003}, {100003, 1}}) {
            const v::image line = noise(lh, lw, 3);
            const v::cl_image gline(line);
            CHECK(close(flt::box_blur(gline, 5), flt::box_blur(line, 5), 1e-4f));
            CHECK(close(flt::median_blur(gline, 3), flt::median_blur(line, 3), 0.0f));
            CHECK(close(geo::flip_horizontal(gline), geo::flip_horizontal(line), 0.0f));
        }
    }
}

int main() {
    if (cognitive::device::opencl::devices().empty()) {
        std::puts("no OpenCL device: skipped");
        return 77;
    }
    namespace col = v::color;
    namespace flt = v::filter;
    namespace edg = v::edge;
    namespace geo = v::geometry;
    namespace mor = v::morphology;
    namespace seg = v::segmentation;
    constexpr float tol = 1e-4f;
    const v::border_mode borders[] = {v::border_mode::constant, v::border_mode::replicate, v::border_mode::reflect};

    for (const auto& [h, w] : {std::pair<std::size_t, std::size_t>{17, 23}, {1, 5}, {4, 1}, {2, 3}}) {
        const v::image a = noise(h, w, 3);
        const v::cl_image g(a);
        CHECK(close(g, a, 0.0f));
        const v::image gray = col::to_grayscale(a);
        const v::cl_image ggray = col::to_grayscale(g);
        CHECK(close(ggray, gray, tol));
        CHECK(close(col::to_grayscale(v::cl_image(noise(h, w, 4))), col::to_grayscale(noise(h, w, 4)), tol));
        CHECK(close(col::gray_to_rgb(ggray), col::gray_to_rgb(gray), tol));
        CHECK(close(col::rgb_to_hsv(g), col::rgb_to_hsv(a), tol));
        CHECK(close(col::hsv_to_rgb(col::rgb_to_hsv(g)), a, 1e-3f));
        CHECK(close(col::invert(g), col::invert(a), 0.0f));
        CHECK(close(col::adjust_brightness_contrast(g, 1.5f, -20.f), col::adjust_brightness_contrast(a, 1.5f, -20.f), tol));
        CHECK(close(col::clamp_pixels(g, 30.f, 200.f), col::clamp_pixels(a, 30.f, 200.f), 0.0f));

        const cognitive::tensor<float> k2({{1.f, 0.f, -1.f}, {2.f, .5f, -2.f}, {1.f, 3.f, -1.f}});
        const cognitive::tensor<float> kx({.1f, .2f, .3f, .2f, .2f}), ky({1.f, -2.f, 3.f});
        for (const auto b : borders) {
            CHECK(close(flt::filter_2d(g, k2, b, 7.f), flt::filter_2d(a, k2, b, 7.f), tol));
            CHECK(close(flt::filter_separable(g, kx, ky, b, 9.f), flt::filter_separable(a, kx, ky, b, 9.f), tol));
            CHECK(close(flt::bilateral_filter(g, 5, 40., 2., b), flt::bilateral_filter(a, 5, 40., 2., b), 1e-3f));
        }
        CHECK(close(flt::box_blur(g, 5), flt::box_blur(a, 5), tol));
        CHECK(close(flt::gaussian_blur(g, 0, 1.3), flt::gaussian_blur(a, 0, 1.3), tol));
        for (const std::size_t k : {1u, 3u, 7u}) CHECK(close(flt::median_blur(g, k), flt::median_blur(a, k), 0.0f));

        CHECK(close(edg::sobel(g), edg::sobel(a), tol));
        CHECK(close(edg::scharr_x(g), edg::scharr_x(a), tol));
        CHECK(close(edg::scharr_y(g), edg::scharr_y(a), tol));
        CHECK(close(edg::scharr(g), edg::scharr(a), tol));
        CHECK(close(edg::laplacian(g, edg::laplacian_kernel::eight_neighbour),
                    edg::laplacian(a, edg::laplacian_kernel::eight_neighbour), tol));
        CHECK(close(edg::laplacian_of_gaussian(g), edg::laplacian_of_gaussian(a), 1e-2f));

        CHECK(close(mor::erode(g, 3, 2), mor::erode(a, 3, 2), 0.0f));
        CHECK(close(mor::dilate(g, 5), mor::dilate(a, 5), 0.0f));
        CHECK(close(mor::morphology_open(g), mor::morphology_open(a), 0.0f));
        CHECK(close(mor::morphology_close(g), mor::morphology_close(a), 0.0f));

        for (const auto t : {seg::threshold_type::binary, seg::threshold_type::binary_inv, seg::threshold_type::trunc,
                             seg::threshold_type::to_zero, seg::threshold_type::to_zero_inv}) {
            CHECK(close(seg::threshold(g, 100., 200., t), seg::threshold(a, 100., 200., t), 0.0f));
        }
        CHECK(seg::otsu_threshold(ggray) == seg::otsu_threshold(gray));

        const cognitive::tensor<double> affine({{0.9, 0.2, 1.5}, {-0.1, 1.1, -0.7}});
        const cognitive::tensor<double> persp({{1.0, 0.1, 0.5}, {0.05, 0.9, 1.0}, {0.001, 0.002, 1.0}});
        for (const auto m : {geo::interpolation::nearest, geo::interpolation::bilinear, geo::interpolation::bicubic}) {
            CHECK(close(geo::resize(g, 31, 11, m), geo::resize(a, 31, 11, m), tol));
            CHECK(close(geo::scale(g, 2.0, m), geo::scale(a, 2.0, m), tol));
            for (const auto b : borders) {
                CHECK(close(geo::warp_affine(g, affine, 19, 21, m, b, 5.f), geo::warp_affine(a, affine, 19, 21, m, b, 5.f), tol));
                CHECK(close(geo::warp_perspective(g, persp, 19, 21, m, b, 5.f),
                            geo::warp_perspective(a, persp, 19, 21, m, b, 5.f), tol));
            }
        }
    }

    const v::cl_image g(noise(8, 8, 3));
    CHECK(throws([&] { flt::box_blur(g, 4); }));
    CHECK(throws([&] { col::gray_to_rgb(g); }));
    CHECK(throws([&] { geo::resize(g, 0, 3); }));
    CHECK(throws([&] { edg::gradient_magnitude(g, col::to_grayscale(g)); }));
    test_geometry_and_masks();
    test_members_and_inplace();
    test_filter_paths();
    test_batch_and_frames();
    test_large_images();
    std::size_t found = 0;
    test_features(found);
    CHECK(found > 100);   // the comparisons above compared real results, not empty lists
    return test::exit_code();
}
