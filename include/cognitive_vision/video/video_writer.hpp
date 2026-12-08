#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/video/video_frame.hpp>
#include <cognitive_vision/video/video_options.hpp>

/**
 * @file video/video_writer.hpp
 * @brief Encoding frames into a video file with FFmpeg (libavformat / libavcodec / libswscale).
 *
 * `save_video` (video/io.hpp) writes a whole collection at once; `video_writer` writes frame by frame, so a
 * long video never has to be in memory:
 *
 *     vision::video::video_reader in("in.mp4");
 *     vision::video::video_writer out("out.mp4", in.encode_options());
 *     while (auto frame = in.read()) out.write(process(frame->to_image()));
 *     out.close();
 *
 * Frames are timed by their order and the frame rate; the time stamps of the frames are not used. The file
 * has no audio.
 */

namespace cognitive::vision::video {
    class video_writer {
    public:
        /// Checks `options`, the container and the encoder; the file itself is created by the first `write()`
        /// (the size of the picture may come from that frame). Throws `std::invalid_argument` for invalid
        /// options (E0932) or an encoder that is not in this FFmpeg build (E0936).
        video_writer(const std::string& path, const video_options& options = {});
        /// Finishes the file when `close()` was not called; errors are swallowed there, so call `close()`
        /// to learn about them.
        ~video_writer();
        video_writer(video_writer&&) noexcept;
        video_writer& operator=(video_writer&&) noexcept;
        video_writer(const video_writer&) = delete;
        video_writer& operator=(const video_writer&) = delete;

        /// Encodes one frame. A frame of another size than the video is an error (E0934) unless
        /// `video_options::width` and `height` are set, in which case it is scaled. Throws
        /// `std::runtime_error` (E0935) when the encoder or the file fails, or when the writer is already
        /// closed.
        void write(const video_frame& frame);
        /// Encodes a picture (1, 3 or 4 channels; E0903 otherwise).
        void write(const image& picture);

        /// Flushes the encoder and finishes the file. Throws E0933 when no frame was written. Calling it
        /// again does nothing.
        void close();

        /// Frames written so far.
        std::int64_t frames_written() const noexcept;
        /// Size of the encoded picture; 0 until the first frame is written (unless the options give it).
        std::size_t width() const noexcept;
        std::size_t height() const noexcept;
        const std::string& path() const noexcept;
        /// The options as given.
        const video_options& options() const noexcept;

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
    };
}
