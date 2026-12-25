#include <algorithm>
#include <cctype>

#include <sndfile.h>

#include <cognitive/log/report.hpp>

#include "codec/format.hpp"

namespace cognitive::wave::detail {
    namespace {
        // Values from sndfile.h, spelled out so that releases older than 1.1 (no MPEG) still compile.
        constexpr int mpeg_container = 0x230000, mpeg_layer_3 = 0x0082, opus_codec = 0x0064;

        audio_format from_extension(const std::string& path) {
            const auto dot = path.find_last_of('.');
            std::string ext = dot == std::string::npos ? std::string{} : path.substr(dot + 1);
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (ext == "wav")  return audio_format::wav;
            if (ext == "flac") return audio_format::flac;
            if (ext == "ogg")  return audio_format::ogg;
            if (ext == "opus") return audio_format::opus;
            if (ext == "mp3")  return audio_format::mp3;
            if (ext == "aif" || ext == "aiff") return audio_format::aiff;
            if (ext == "au")   return audio_format::au;
            if (ext == "caf")  return audio_format::caf;
            log::raise<log::code::audio_format>("save_audio()", "unknown file extension in '" + path + "'");
        }

        /// `sf_format_check` accepts MPEG even in a build without an MP3 encoder, so ask for the
        /// list of encodings this libsndfile really has.
        bool has_encoding(int codec) {
            int count = 0;
            sf_command(nullptr, SFC_GET_FORMAT_SUBTYPE_COUNT, &count, sizeof(count));
            for (int i = 0; i < count; ++i) {
                SF_FORMAT_INFO info{};
                info.format = i;
                if (sf_command(nullptr, SFC_GET_FORMAT_SUBTYPE, &info, sizeof(info)) == 0 && info.format == codec) {
                    return true;
                }
            }
            return false;
        }
    }

    format_choice choose_format(const std::string& path, const encoder_options& options,
                                int sample_rate, int channels) {
        const audio_format kind = options.format == audio_format::automatic ? from_extension(path) : options.format;

        int container = SF_FORMAT_WAV, codec = 0;
        switch (kind) {
            case audio_format::automatic:
            case audio_format::wav:  container = SF_FORMAT_WAV;  break;
            case audio_format::flac: container = SF_FORMAT_FLAC; break;
            case audio_format::ogg:  container = SF_FORMAT_OGG;  codec = SF_FORMAT_VORBIS; break;
            case audio_format::opus: container = SF_FORMAT_OGG;  codec = opus_codec; break;
            case audio_format::mp3:  container = mpeg_container; codec = mpeg_layer_3; break;
            case audio_format::aiff: container = SF_FORMAT_AIFF; break;
            case audio_format::au:   container = SF_FORMAT_AU;   break;
            case audio_format::caf:  container = SF_FORMAT_CAF;  break;
        }
        const bool lossy = codec != 0;

        if (options.samples != sample_format::automatic) {
            if (lossy) log::raise<log::code::audio_format>("save_audio()", "this format has its own encoding; leave `samples` automatic");
            switch (options.samples) {
                case sample_format::pcm_16:  codec = SF_FORMAT_PCM_16; break;
                case sample_format::pcm_24:  codec = SF_FORMAT_PCM_24; break;
                case sample_format::pcm_32:  codec = SF_FORMAT_PCM_32; break;
                case sample_format::float32: codec = SF_FORMAT_FLOAT;  break;
                case sample_format::float64: codec = SF_FORMAT_DOUBLE; break;
                case sample_format::automatic: break;
            }
        } else if (!lossy) {
            codec = SF_FORMAT_PCM_16;
        }

        SF_INFO probe{};
        probe.samplerate = sample_rate;
        probe.channels = channels;
        probe.format = container | codec;
        if (sf_format_check(&probe) == 0 || (lossy && !has_encoding(codec))) {
            log::raise<log::code::audio_format>("save_audio()",
                "libsndfile cannot write '" + path + "' with " + std::to_string(channels) + " channel(s) at "
                + std::to_string(sample_rate) + " Hz in this encoding");
        }
        return {probe.format, lossy, codec == SF_FORMAT_FLOAT || codec == SF_FORMAT_DOUBLE};
    }
}
