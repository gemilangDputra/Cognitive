#include <algorithm>

#include <cognitive/log/report.hpp>
#include <cognitive_vision/video/io.hpp>
#include <cognitive_vision/video/video_reader.hpp>
#include <cognitive_vision/video/video_writer.hpp>

namespace cognitive::vision::video {
    std::vector<video_frame> load_video(const std::string& path, const load_options& options) {
        if (options.first < 0) log::raise<log::code::video_options_invalid>("load_video()", "first", "it must not be negative");
        if (options.count < -1) log::raise<log::code::video_options_invalid>("load_video()", "count", "it must be -1 (to the end) or more");
        if (options.step < 1) log::raise<log::code::video_options_invalid>("load_video()", "step", "it must be at least 1");

        video_reader reader(path);
        std::vector<video_frame> frames;
        if (options.count == 0) return frames;

        for (std::int64_t i = 0; i < options.first; ++i) {
            if (!reader.skip()) log::raise<log::code::video_frame_index>("load_video()", options.first, path, reader.frames_read());
        }
        while (options.count < 0 || static_cast<std::int64_t>(frames.size()) < options.count) {
            auto frame = reader.read();
            if (!frame) break;
            frames.push_back(std::move(*frame));
            for (std::int64_t k = 1; k < options.step; ++k) {
                if (!reader.skip()) break;
            }
        }
        if (frames.empty()) log::raise<log::code::video_frame_index>("load_video()", options.first, path, reader.frames_read());
        return frames;
    }

    void save_video(std::span<const video_frame> frames, const std::string& path, const video_options& options) {
        if (frames.empty()) log::raise<log::code::video_frames_empty>("save_video()", path);
        video_writer writer(path, options);
        for (const video_frame& frame : frames) writer.write(frame);
        writer.close();
    }

    void save_video(std::span<const image> pictures, const std::string& path, const video_options& options) {
        if (pictures.empty()) log::raise<log::code::video_frames_empty>("save_video()", path);
        video_writer writer(path, options);
        for (const image& picture : pictures) writer.write(picture);
        writer.close();
    }
}
