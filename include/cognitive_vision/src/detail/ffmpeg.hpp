#pragma once

// Private FFmpeg helpers shared by the video sources (not installed, not part of the public API).

#include <cmath>
#include <string>

extern "C" {
#include <libavutil/error.h>
#include <libavutil/rational.h>
}

namespace cognitive::vision::detail {
    /// The text of an FFmpeg error code.
    inline std::string ff_error(int code) {
        char buffer[AV_ERROR_MAX_STRING_SIZE] = {0};
        av_strerror(code, buffer, sizeof buffer);
        return buffer;
    }

    /// A frame rate as an exact fraction: the NTSC rates (23.976, 29.97, 59.94) keep their 1001 denominator.
    inline AVRational fps_to_rational(double fps) {
        const double ntsc = fps * 1.001;
        if (std::fabs(fps - std::round(fps)) > 1e-6 && std::fabs(ntsc - std::round(ntsc)) < 1e-3) {
            return AVRational{static_cast<int>(std::llround(ntsc)) * 1000, 1001};
        }
        return av_d2q(fps, 100000);
    }
}
