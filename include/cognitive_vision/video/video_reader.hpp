#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <cognitive_vision/module.hpp>
#include <cognitive_vision/video/video_frame.hpp>
#include <cognitive_vision/video/video_options.hpp>

/**
 * @file video/video_reader.hpp
 * @brief Decoding the frames of a video file with FFmpeg (libavformat / libavcodec / libswscale).
 *
 *     vision::video_reader video("clip.mp4");
 *     while (auto frame = video.read()) {
 *         vision::image picture = frame->to_image();
 *         ...
 *     }
 */

namespace cognitive::vision::video {
    class video_reader {
    public:
        /// Opens the first video stream of `path`. Throws `std::runtime_error` (E0921) when the file or
        /// its video stream cannot be opened.
        explicit video_reader(const std::string& path);
        ~video_reader();
        video_reader(video_reader&&) noexcept;
        video_reader& operator=(video_reader&&) noexcept;
        video_reader(const video_reader&) = delete;
        video_reader& operator=(const video_reader&) = delete;

        std::size_t width() const noexcept;
        std::size_t height() const noexcept;
        /// Average frames per second (0 when the container does not say).
        double fps() const noexcept;
        /// Length in seconds (0 when the container does not say).
        double duration_seconds() const noexcept;
        /// Frames announced by the container, or estimated from duration and fps (0 when unknown).
        /// Only `read()` returning an empty value tells where the video really ends.
        std::int64_t frame_count() const noexcept;
        /// Frames returned by `read()` so far; it is also the index of the next frame.
        std::int64_t frames_read() const noexcept;
        const std::string& path() const noexcept;

        /// The next frame as `rgb24`, or an empty value at the end of the video. Throws
        /// `std::runtime_error` (E0922) when the data cannot be decoded.
        std::optional<video_frame> read();

        /// Decodes the next frame and drops it, without converting its pixels (cheaper than `read()`).
        /// Returns false at the end of the video. The frame counts in `frames_read()`.
        bool skip();

        /// The options that write frames like the ones of this video: its frame rate, picture size, bit rate,
        /// the encoder of its codec (empty when FFmpeg has none) and its 8-bit pixel format (empty when it
        /// has another kind). `crf` and the other quality settings stay unset, so set them to taste:
        ///
        ///     auto options = video.encode_options();
        ///     options.crf = 20;                       // quality instead of the source's bit rate
        ///     save_video(frames, "out.mp4", options);
        video_options encode_options() const;

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
    };

    /// `encode_options()` of the video at `path`, without keeping a reader. Throws like the constructor.
    video_options read_video_options(const std::string& path);

    /// Decodes up to the frame with the (0-based) `index` and returns it. Throws `std::out_of_range`
    /// (E0923) when the video has fewer frames.
    video_frame read_video_frame(const std::string& path, std::int64_t index);
}
