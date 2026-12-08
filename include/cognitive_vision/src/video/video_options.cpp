#include <cstdio>

#include <cognitive_vision/video/video_options.hpp>

namespace cognitive::vision::video {
    std::string to_string(const video_options& o) {
        std::string out;
        const auto add = [&out](const std::string& name, const std::string& value) {
            if (!out.empty()) out += ' ';
            out += name + '=' + value;
        };
        const auto text = [&add](const char* name, const std::string& value) {
            if (!value.empty()) add(name, value);
        };
        char fps[32];
        std::snprintf(fps, sizeof fps, "%g", o.fps);

        text("codec", o.codec);
        text("container", o.container);
        add("fps", fps);
        if (o.crf) add("crf", std::to_string(*o.crf));
        if (o.qscale) add("qscale", std::to_string(*o.qscale));
        if (o.bitrate > 0) add("bitrate", std::to_string(o.bitrate));
        text("preset", o.preset);
        text("tune", o.tune);
        text("profile", o.profile);
        text("pix_fmt", o.pix_fmt);
        if (o.gop > 0) add("gop", std::to_string(o.gop));
        if (o.max_b_frames >= 0) add("max_b_frames", std::to_string(o.max_b_frames));
        if (o.threads > 0) add("threads", std::to_string(o.threads));
        if (o.width > 0 && o.height > 0) add("size", std::to_string(o.width) + "x" + std::to_string(o.height));
        for (const auto& [key, value] : o.codec_options) add("codec_option:" + key, value);
        for (const auto& [key, value] : o.container_options) add("container_option:" + key, value);
        return out;
    }
}
