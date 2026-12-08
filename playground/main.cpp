#include <cstddef>
#include <iostream>
#include <vector>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/io.hpp>

#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image_processing/feature/harris.hpp>
#include <cognitive_vision/image_processing/feature/hough.hpp>

using namespace cognitive::vision;

// Convert grayscale or RGB image into an RGB canvas.
image make_rgb_canvas(const image& src) {
    image canvas(src.height(), src.width(), 3);

    for (std::size_t y = 0; y < src.height(); ++y) {
        for (std::size_t x = 0; x < src.width(); ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                const std::size_t channel =
                    src.channels() == 1 ? 0 : c;

                canvas.data()(y, x, c) =
                    src.at(y, x, channel);
            }
        }
    }

    return canvas;
}

// Paint one RGB pixel.
void paint(
    image& canvas,
    std::ptrdiff_t x,
    std::ptrdiff_t y,
    float r,
    float g,
    float b
) {
    if (x < 0 || y < 0 ||
        x >= static_cast<std::ptrdiff_t>(canvas.width()) ||
        y >= static_cast<std::ptrdiff_t>(canvas.height())) {
        return;
    }

    canvas.data()(y, x, 0) = r;
    canvas.data()(y, x, 1) = g;
    canvas.data()(y, x, 2) = b;
}

// Draw a cross marker.
void draw_cross(
    image& canvas,
    std::size_t x,
    std::size_t y,
    std::ptrdiff_t size,
    float r,
    float g,
    float b
) {
    const auto cx = static_cast<std::ptrdiff_t>(x);
    const auto cy = static_cast<std::ptrdiff_t>(y);

    for (std::ptrdiff_t d = -size; d <= size; ++d) {
        paint(canvas, cx + d, cy, r, g, b);
        paint(canvas, cx, cy + d, r, g, b);
    }
}

// Draw a line segment.
void draw_segment(
    image& canvas,
    const feature::line_segment& line,
    float r,
    float g,
    float b
) {
    const double dx = line.x2 - line.x1;
    const double dy = line.y2 - line.y1;

    const int steps =
        static_cast<int>(std::hypot(dx, dy) * 2) + 1;

    for (int i = 0; i <= steps; ++i) {
        const double t = static_cast<double>(i) / steps;

        paint(
            canvas,
            static_cast<std::ptrdiff_t>(
                std::lround(line.x1 + t * dx)
            ),
            static_cast<std::ptrdiff_t>(
                std::lround(line.y1 + t * dy)
            ),
            r, g, b
        );
    }
}

// Draw a circle.
void draw_circle(
    image& canvas,
    const feature::circle& circle,
    float r,
    float g,
    float b
) {
    constexpr double pi = 3.14159265358979323846;

    for (int deg = 0; deg < 360; ++deg) {
        const double angle = deg * pi / 180.0;

        paint(
            canvas,
            static_cast<std::ptrdiff_t>(
                std::lround(circle.x + circle.radius * std::cos(angle))
            ),
            static_cast<std::ptrdiff_t>(
                std::lround(circle.y + circle.radius * std::sin(angle))
            ),
            r, g, b
        );
    }
}

int main() {
    // =================================================
    // 1. Load Image
    // =================================================

    image original = load_image("photo.jpeg");

    save_image(original, "output/01_original.jpg");

    // =================================================
    // 2. Color Conversion
    // =================================================

    image gray = color::to_grayscale(original);

    save_image(gray, "output/02_grayscale.jpg");

    // =================================================
    // 3. Image Filtering
    // =================================================

    image gaussian = filter::gaussian_blur(
        gray, 5, 1.4
    );

    image median = filter::median_blur(
        gray, 3
    );

    image bilateral = filter::bilateral_filter(
        gray, 5, 50.0, 3.0
    );

    save_image(gaussian, "output/03_gaussian.jpg");
    save_image(median, "output/04_median.jpg");
    save_image(bilateral, "output/05_bilateral.jpg");

    // =================================================
    // 4. Edge Detection
    // =================================================

    image edges = edge::canny(
        gaussian, 50, 150
    );

    save_image(edges, "output/06_canny.jpg");

    // =================================================
    // 5. Harris Corner Detection
    // =================================================

    feature::corner_params corner_config;

    corner_config.block_size = 3;
    corner_config.k = 0.04;
    corner_config.quality_level = 0.02;
    corner_config.min_distance = 6;
    corner_config.max_corners = 100;

    auto corners = feature::harris_corners(
        gaussian, corner_config
    );

    image harris_result = make_rgb_canvas(original);

    for (const auto& corner : corners) {
        draw_cross(
            harris_result,
            corner.x,
            corner.y,
            4,
            255.0f, 0.0f, 0.0f
        );
    }

    save_image(harris_result, "output/07_harris.jpg");

    // =================================================
    // 6. Hough Line Detection
    // =================================================

    auto lines = feature::hough_lines(
        edges,
        {
            .threshold = 80,
            .max_lines = 10
        }
    );

    image line_result = make_rgb_canvas(original);

    for (const auto& line : lines) {
        // Visualization can be added using your
        // infinite-line drawing implementation.
    }

    save_image(line_result, "output/08_hough_lines.jpg");

    // =================================================
    // 7. Hough Segment Detection
    // =================================================

    auto segments = feature::hough_segments(
        edges,
        {
            .threshold = 40,
            .min_length = 30.0,
            .max_gap = 10.0
        }
    );

    image segment_result = make_rgb_canvas(original);

    for (const auto& segment : segments) {
        draw_segment(
            segment_result,
            segment,
            0.0f, 255.0f, 0.0f
        );
    }

    save_image(segment_result, "output/09_hough_segments.jpg");

    // =================================================
    // 8. Hough Circle Detection
    // =================================================

    auto circles = feature::hough_circles(
        original,
        15,
        60,
        {
            .max_circles = 5
        }
    );

    image circle_result = make_rgb_canvas(original);

    for (const auto& circle : circles) {
        draw_circle(
            circle_result,
            circle,
            0.0f, 128.0f, 255.0f
        );
    }

    save_image(circle_result, "output/10_hough_circles.jpg");

    // =================================================
    // 9. Report
    // =================================================

    std::cout << "Cognitive Vision Demo Completed\n\n";

    std::cout << "Image: " << original.width()
              << "x" << original.height() << '\n';

    std::cout << "Channels: " << original.channels() << '\n';

    std::cout << "Harris corners: " << corners.size() << '\n';
    std::cout << "Hough lines: " << lines.size() << '\n';
    std::cout << "Hough segments: " << segments.size() << '\n';
    std::cout << "Hough circles: " << circles.size() << '\n';

    std::cout << "\nOutput saved in output/\n";

    return 0;
}