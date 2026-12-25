#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

#include <cognitive_wave/codec/encoder.hpp>

#include "codec/format.hpp"
#include "detail/checks.hpp"
#include "detail/sndfile.hpp"

namespace cognitive::wave {
    struct audio_encoder::impl {
        std::string path;
        detail::sndfile_handle file;
        std::size_t sample_rate = 0;
        std::size_t channels = 0;
        bool floating = false;
    };

    audio_encoder::audio_encoder(const std::string& path, std::size_t sample_rate, std::size_t channels,
                                 const encoder_options& options, const signal_metadata& metadata)
        : impl_(std::make_unique<impl>()) {
        constexpr std::string_view where = "audio_encoder()";
        if (sample_rate == 0 || sample_rate > INT_MAX) log::raise<log::code::signal_parameter>(where, "sample rate", sample_rate);
        if (channels == 0 || channels > INT_MAX) log::raise<log::code::signal_parameter>(where, "channel count", channels);
        if (options.quality && !(*options.quality >= 0.0 && *options.quality <= 1.0)) {
            log::raise<log::code::signal_parameter>(where, "quality", *options.quality);
        }
        const auto choice = detail::choose_format(path, options, static_cast<int>(sample_rate),
                                                  static_cast<int>(channels));
        SF_INFO header{};
        header.samplerate = static_cast<int>(sample_rate);
        header.channels = static_cast<int>(channels);
        header.format = choice.format;

        impl_->path = path;
        impl_->sample_rate = sample_rate;
        impl_->channels = channels;
        impl_->floating = choice.floating;
        impl_->file.reset(sf_open(path.c_str(), SFM_WRITE, &header));
        if (!impl_->file) log::raise<log::code::audio_open>(where, path, "writing", sf_strerror(nullptr));

        sf_command(impl_->file.get(), SFC_SET_CLIPPING, nullptr, SF_TRUE);
        if (choice.lossy && options.quality) {
            double quality = *options.quality;
            sf_command(impl_->file.get(), SFC_SET_VBR_ENCODING_QUALITY, &quality, sizeof(quality));
        }
        // Before the first sample. A format that has no place for a field ignores it.
        for (const auto& [id, field] : detail::metadata_fields) {
            if (!(metadata.*field).empty()) sf_set_string(impl_->file.get(), id, (metadata.*field).c_str());
        }
    }

    audio_encoder::~audio_encoder() = default;
    audio_encoder::audio_encoder(audio_encoder&&) noexcept = default;
    audio_encoder& audio_encoder::operator=(audio_encoder&&) noexcept = default;

    void audio_encoder::write(const signal& block) {
        constexpr std::string_view where = "audio_encoder::write()";
        if (!impl_->file) log::raise<log::code::audio_encode>(where, impl_->path, "the encoder is closed");
        if (block.sample_rate() != impl_->sample_rate) {
            log::raise<log::code::signal_rate_mismatch>(where, impl_->sample_rate, block.sample_rate());
        }
        if (block.channels() != impl_->channels) {
            log::raise<log::code::signal_channel_mismatch>(where, impl_->channels, block.channels());
        }
        const std::vector<float> samples = block.to_vector();
        detail::require_finite(samples, where);
        if (!impl_->floating) {
            float largest = 0.0f;
            for (float x : samples) largest = std::max(largest, std::fabs(x));
            if (largest > 1.0f) log::warn<log::code::audio_clipping>(where, largest);
        }
        for (std::size_t done = 0; done < block.frames();) {
            const std::size_t count = std::min(detail::io_block_frames, block.frames() - done);
            const sf_count_t wrote = sf_writef_float(impl_->file.get(), samples.data() + done * impl_->channels,
                                                     static_cast<sf_count_t>(count));
            if (wrote != static_cast<sf_count_t>(count)) {
                log::raise<log::code::audio_encode>(where, impl_->path, sf_strerror(impl_->file.get()));
            }
            done += count;
        }
    }

    void audio_encoder::close() {
        if (!impl_->file) return;
        const int result = sf_close(impl_->file.release());
        if (result != 0) {
            log::raise<log::code::audio_encode>("audio_encoder::close()", impl_->path, sf_error_number(result));
        }
    }

    void save_audio(const signal& input, const std::string& path, const encoder_options& options) {
        audio_encoder out(path, input.sample_rate(), input.channels(), options, input.metadata());
        out.write(input);
        out.close();
    }
}
