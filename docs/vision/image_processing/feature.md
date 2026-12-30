# Feature Detection

Namespace: `cognitive::vision::feature`. Headers: `<cognitive_vision/image_processing/feature/harris.hpp>`, `<cognitive_vision/image_processing/feature/hough.hpp>`.

Coordinates: x to the right, y downward, origin at the center of the top-left pixel.

## Corner responses

```cpp
image harris_response(const image& img, std::size_t block_size = 3, double k = 0.04, border_mode border = border_mode::reflect);
image shi_tomasi_response(const image& img, std::size_t block_size = 3, border_mode border = border_mode::reflect);
```

1-channel response maps.

## Corners

```cpp
std::vector<corner> harris_corners(const image& img, const corner_params& params = {});
std::vector<corner> shi_tomasi_corners(const image& img, const corner_params& params = {});
```

`corner{x, y, response}`, strongest first. `corner_params`: `block_size` 3, `k` 0.04, `quality_level` 0.01, `min_distance` 5, `max_corners` 0 (all), `border`.

## hough_lines

```cpp
std::vector<hough_line> hough_lines(const image& edges, const hough_line_params& params = {});
```

Input is a 1-channel edge mask. `hough_line{rho, theta, votes}`. Params: `rho_resolution` 1, `theta_resolution` 1°, `threshold` 100, `max_lines` 0.

## hough_segments

```cpp
std::vector<line_segment> hough_segments(const image& edges, const hough_segment_params& params = {});
```

`line_segment{x1, y1, x2, y2}`. Params: resolutions, `threshold` 50, `min_length` 30, `max_gap` 10, `max_segments` 0.

## hough_circles

```cpp
std::vector<circle> hough_circles(const image& img, std::size_t min_radius, std::size_t max_radius,
                                  const hough_circle_params& params = {});
```

Runs Canny internally. `circle{x, y, radius, votes}`. Params: `canny_threshold` 100, `vote_ratio` 0.5, `min_distance` 0, `max_circles` 0.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
auto corners = vision::feature::harris_corners(img, {.max_corners = 100});
```

## Notes

- Color input to the corner detectors is converted to gray.

## See also

[Vision index](../index.md), [Image](../image.md)
