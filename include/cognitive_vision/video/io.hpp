#pragma once

#include <span>
#include <string>
#include <vector>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/video/load_options.hpp>
#include <cognitive_vision/video/video_frame.hpp>
#include <cognitive_vision/video/video_options.hpp>

/**
 * @file video/io.hpp
 * @brief Reading and writing whole videos: `load_video` and `save_video` (FFmpeg).
 *
 *     auto frames = vision::video::load_video("in.mp4", {.first = 100, .count = 50});
 *     vision::video::save_video(frames, "out.mp4", {.codec = "libx264", .fps = 25, .crf = 20});
 *
 * For very long videos use `video_reader` / `video_writer` instead: they work one frame at a time.
 */

namespace cognitive::vision::video {
    /// Decodes the frames chosen by `options` (all by default) as `rgb24` frames whose `index()` is their
    /// position in the video. Throws `std::runtime_error` when the file cannot be opened or decoded (E0921,
    /// E0922), `std::invalid_argument` for bad `options` (E0932) and `std::out_of_range` when the video
    /// ends before `options.first` (E0923).
    std::vector<video_frame> load_video(const std::string& path, const load_options& options = {});

    /// Encodes `frames` (at least one) into `path`; the container comes from the extension or
    /// `options.container`. The file is overwritten. Errors: E0932 (bad options), E0933 (no frame), E0934
    /// (frame of another size), E0935 (encoder or file failure), E0936 (unknown encoder).
    void save_video(std::span<const video_frame> frames, const std::string& path, const video_options& options = {});

    /// The same for pictures (1, 3 or 4 channels each).
    void save_video(std::span<const image> pictures, const std::string& path, const video_options& options = {});
}
