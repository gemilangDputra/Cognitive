#include <algorithm>
#include <vector>

#include <cognitive_wave/codec/decoder.hpp>

#include "detail/checks.hpp"
#include "detail/sndfile.hpp"

namespace cognitive::wave {
    namespace {
        std::string format_name(int format) {
            SF_FORMAT_INFO info{};
            info.format = format;
            if (sf_command(nullptr, SFC_GET_FORMAT_INFO, &info, sizeof(info)) != 0 || !info.name) return "unknown";
            return info.name;
        }

        /// Appends up to `max_frames` frames to `out`; returns the number read.
        std::size_t read_frames(SNDFILE* file, std::size_t channels, std::size_t max_frames,
                                std::vector<float>& out, const std::string& path) {
            std::size_t total = 0;
            while (total < max_frames) {
                const std::size_t wanted = std::min(detail::io_block_frames, max_frames - total);
                const std::size_t start = out.size();
                out.resize(start + wanted * channels);
                const sf_count_t got = sf_readf_float(file, out.data() + start, static_cast<sf_count_t>(wanted));
                out.resize(start + static_cast<std::size_t>(std::max<sf_count_t>(got, 0)) * channels);
                if (sf_error(file) != SF_ERR_NO_ERROR) {
                    log::raise<log::code::audio_decode>("audio_decoder::read()", path, sf_strerror(file));
                }
                if (got <= 0) break;
                total += static_cast<std::size_t>(got);
            }
            return total;
        }
    }

    struct audio_decoder::impl {
        std::string path;
        detail::sndfile_handle file;
        audio_info info;
        signal_metadata metadata;

        signal make(const std::vector<float>& samples) const {
            signal out = signal::from_samples(samples, info.sample_rate, info.channels);
            out.metadata() = metadata;
            return out;
        }
    };

    audio_decoder::audio_decoder(const std::string& path) : impl_(std::make_unique<impl>()) {
        SF_INFO header{};
        impl_->path = path;
        impl_->file.reset(sf_open(path.c_str(), SFM_READ, &header));
        if (!impl_->file) {
            log::raise<log::code::audio_open>("audio_decoder()", path, "reading", sf_strerror(nullptr));
        }
        impl_->info.sample_rate = static_cast<std::size_t>(header.samplerate);
        impl_->info.channels = static_cast<std::size_t>(header.channels);
        impl_->info.frames = static_cast<std::size_t>(std::max<sf_count_t>(header.frames, 0));
        impl_->info.format = format_name(header.format & SF_FORMAT_TYPEMASK);
        impl_->info.encoding = format_name(header.format & SF_FORMAT_SUBMASK);
        for (const auto& [id, field] : detail::metadata_fields) {
            if (const char* text = sf_get_string(impl_->file.get(), id)) impl_->metadata.*field = text;
        }
    }

    audio_decoder::~audio_decoder() = default;
    audio_decoder::audio_decoder(audio_decoder&&) noexcept = default;
    audio_decoder& audio_decoder::operator=(audio_decoder&&) noexcept = default;

    const audio_info& audio_decoder::info() const noexcept { return impl_->info; }
    const signal_metadata& audio_decoder::metadata() const noexcept { return impl_->metadata; }

    std::optional<signal> audio_decoder::read(std::size_t max_frames) {
        if (max_frames == 0) log::raise<log::code::signal_parameter>("audio_decoder::read()", "max_frames", 0);
        std::vector<float> samples;
        if (read_frames(impl_->file.get(), impl_->info.channels, max_frames, samples, impl_->path) == 0) {
            return std::nullopt;
        }
        return impl_->make(samples);
    }

    signal audio_decoder::read_all() {
        std::vector<float> samples;
        if (read_frames(impl_->file.get(), impl_->info.channels, static_cast<std::size_t>(-1),
                        samples, impl_->path) == 0) {
            log::raise<log::code::signal_empty>("audio_decoder::read_all()", std::size_t{0}, impl_->info.channels);
        }
        return impl_->make(samples);
    }

    signal load_audio(const std::string& path) { return audio_decoder(path).read_all(); }
}
