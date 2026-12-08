#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include <cognitive_vision/module.hpp>

/**
 * @file video/video_options.hpp
 * @brief `video_options`: how a video is encoded (codec, frame rate, quality, size, ...).
 *
 * Plain aggregate: set only what you need, with designated initializers.
 *
 *     video_options options{.codec = "libx264", .fps = 24, .crf = 18, .preset = "slow"};
 *     save_video(frames, "out.mp4", options);
 *
 * The options of an existing video come from `video_reader::encode_options()`, so processed frames can be
 * written back with the settings of their source.
 */

namespace cognitive::vision::video {
    struct video_options {
        /// Encoder name as FFmpeg knows it ("libx264", "libx265", "libvpx-vp9", "libaom-av1", "mpeg4", "mjpeg",
        /// ...). Empty: the default codec of the container (H.264 for .mp4, MPEG-4 for .avi, ...).
        std::string codec{};
        /// Container (muxer) name ("mp4", "matroska", "avi", "webm", ...). Empty: guessed from the file extension.
        std::string container{};
        /// Frames per second, greater than 0. NTSC rates such as 29.97 are kept exact (30000/1001).
        double fps = 30.0;
        /// Constant quality for codecs that have it (libx264, libx265, libvpx-vp9, libaom-av1, ...): lower is
        /// better, 0 to 63 (x264 / x265: 0 lossless to 51, 18 to 23 is a good range). When set, `bitrate` is
        /// not used. A codec without a crf option ignores it with a warning (see `qscale`).
        std::optional<int> crf{};
        /// Quantiser for the codecs without crf (mpeg4, mpeg2video, mjpeg): 1 (best) to 31 (worst). Codecs
        /// with a crf ignore it. Neither `crf`, `qscale` nor `bitrate` set: crf codecs use their own default,
        /// the others use 4.
        std::optional<int> qscale{};
        /// Target bit rate in bits per second; 0 lets the codec choose. Not used when `crf` is set.
        std::int64_t bitrate = 0;
        /// Speed / compression trade-off of the encoder ("ultrafast" ... "veryslow" for x264 / x265). Empty:
        /// the encoder's default.
        std::string preset{};
        /// Encoder tuning ("film", "animation", "zerolatency", ...). Empty: none.
        std::string tune{};
        /// Encoder profile ("baseline", "main", "high", ...). Empty: the encoder's default.
        std::string profile{};
        /// Pixel format of the encoded video ("yuv420p", "yuv444p", "gray", ...). Empty: yuv420p, or the first
        /// format the encoder supports. `yuv420p` needs an even width and height.
        std::string pix_fmt{};
        /// Frames between two key frames; 0 uses the codec's default.
        int gop = 0;
        /// Largest number of consecutive B-frames; -1 uses the codec's default.
        int max_b_frames = -1;
        /// Encoder threads; 0 picks automatically.
        int threads = 0;
        /// Size of the encoded picture. Both 0: the size of the first frame, and every frame must have it.
        /// Both set: every frame that has another size is scaled to this one.
        std::size_t width = 0;
        std::size_t height = 0;
        /// Any other encoder option, passed as is (for example {"x264-params", "keyint=48"}). Names the
        /// encoder does not know are reported with a warning and ignored.
        std::map<std::string, std::string> codec_options{};
        /// Options of the container (for example {"movflags", "+faststart"} for .mp4).
        std::map<std::string, std::string> container_options{};

        bool operator==(const video_options&) const = default;
    };

    /// The options as one line of `name=value` pairs; unset options are left out (handy for logging).
    std::string to_string(const video_options& options);
}
