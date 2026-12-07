#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/video/pixel_format.hpp>

/**
 * @file video/video_frame.hpp
 * @brief `vision::video_frame`: one decoded picture of a video, with its place in the stream.
 *
 * A frame keeps the pixels the way a decoder delivers them (8 bits per sample, packed, no row
 * padding) together with the index and the time stamp. `to_image()` extracts the picture as a
 * `vision::image` (a float tensor), which is what every image function takes.
 */

namespace cognitive::vision::video {
    class video_frame {
    public:
        /// `data` must hold exactly `width * height * channels_of(format)` bytes (E0917); width and
        /// height must be at least 1. `index` is the position in the video (0 = first frame),
        /// `timestamp_seconds` the presentation time.
        video_frame(std::size_t width, std::size_t height, pixel_format format, std::vector<std::uint8_t> data,
                    std::int64_t index = 0, double timestamp_seconds = 0.0, bool key_frame = false);

        /// A frame holding the (rounded, clamped) samples of `img`: 1 channel becomes `gray8`, 3 `rgb24`, 4
        /// `rgba32`; any other count is an error (E0903).
        static video_frame from_image(const image& img, std::int64_t index = 0, double timestamp_seconds = 0.0,
                                      bool key_frame = false);

        std::size_t width() const noexcept { return width_; }
        std::size_t height() const noexcept { return height_; }
        pixel_format format() const noexcept { return format_; }
        std::size_t channels() const noexcept { return channels_of(format_); }

        /// The packed bytes, row by row, `channels()` bytes per pixel.
        std::span<const std::uint8_t> data() const noexcept { return data_; }

        std::int64_t index() const noexcept { return index_; }
        double timestamp_seconds() const noexcept { return timestamp_seconds_; }
        bool is_key_frame() const noexcept { return key_frame_; }

        /// Extracts the picture: a (height, width, channels) float image on the 0..255 scale. The frame is
        /// not changed.
        image to_image() const;

    private:
        std::size_t width_;
        std::size_t height_;
        pixel_format format_;
        std::vector<std::uint8_t> data_;
        std::int64_t index_;
        double timestamp_seconds_;
        bool key_frame_;
    };
}
