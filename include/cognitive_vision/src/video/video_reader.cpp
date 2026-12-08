#include <cmath>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <cognitive/log/report.hpp>
#include <cognitive_vision/video/video_reader.hpp>
#include "detail/ffmpeg.hpp"

namespace cognitive::vision::video {
    namespace {
        using detail::ff_error;
    }

    struct video_reader::impl {
        std::string path;
        AVFormatContext* format = nullptr;
        AVCodecContext* codec = nullptr;
        SwsContext* scaler = nullptr;
        AVFrame* frame = nullptr;
        AVPacket* packet = nullptr;
        int stream = -1;
        AVRational time_base{0, 1};
        std::size_t width = 0, height = 0;
        double fps = 0.0, duration = 0.0;
        std::int64_t count = 0, produced = 0;
        bool flush_sent = false;
        AVCodecID codec_id = AV_CODEC_ID_NONE;
        AVPixelFormat pix_fmt = AV_PIX_FMT_NONE;
        std::int64_t bit_rate = 0;

        ~impl() {
            sws_freeContext(scaler);
            av_frame_free(&frame);
            av_packet_free(&packet);
            avcodec_free_context(&codec);
            avformat_close_input(&format);
        }

        /// Returns an empty string on success, otherwise the reason.
        std::string open() {
            int rc = avformat_open_input(&format, path.c_str(), nullptr, nullptr);
            if (rc < 0) return ff_error(rc);
            rc = avformat_find_stream_info(format, nullptr);
            if (rc < 0) return ff_error(rc);

            stream = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
            if (stream < 0) return "the file has no video stream";
            AVStream* s = format->streams[stream];

            const AVCodec* decoder = avcodec_find_decoder(s->codecpar->codec_id);
            if (!decoder) return "no decoder is available for the video codec";
            codec = avcodec_alloc_context3(decoder);
            if (!codec) return "out of memory";
            rc = avcodec_parameters_to_context(codec, s->codecpar);
            if (rc < 0) return ff_error(rc);
            rc = avcodec_open2(codec, decoder, nullptr);
            if (rc < 0) return ff_error(rc);

            frame = av_frame_alloc();
            packet = av_packet_alloc();
            if (!frame || !packet) return "out of memory";

            time_base = s->time_base;
            width = static_cast<std::size_t>(codec->width);
            height = static_cast<std::size_t>(codec->height);
            const AVRational rate = s->avg_frame_rate.num > 0 ? s->avg_frame_rate : s->r_frame_rate;
            fps = rate.den > 0 && rate.num > 0 ? av_q2d(rate) : 0.0;
            if (format->duration != AV_NOPTS_VALUE) duration = static_cast<double>(format->duration) / AV_TIME_BASE;
            count = s->nb_frames > 0 ? s->nb_frames
                                     : static_cast<std::int64_t>(std::llround(duration * fps));
            codec_id = s->codecpar->codec_id;
            pix_fmt = codec->pix_fmt;
            bit_rate = s->codecpar->bit_rate > 0 ? s->codecpar->bit_rate
                       : (format->bit_rate > 0 ? format->bit_rate : 0);
            if (width == 0 || height == 0) return "the video has no picture size";
            return {};
        }

        /// Decodes the next frame of the stream into `frame`; false at the end of the video.
        bool next_decoded() {
            for (;;) {
                const int got = avcodec_receive_frame(codec, frame);
                if (got == 0) return true;
                if (got == AVERROR_EOF) return false;
                if (got != AVERROR(EAGAIN)) {
                    log::raise<log::code::video_decode_failed>("video_reader::read()", path, ff_error(got));
                }

                // The decoder wants more input: the next packet of our stream, or the end-of-stream marker.
                if (flush_sent) return false;
                const int rc = av_read_frame(format, packet);
                if (rc < 0) {
                    avcodec_send_packet(codec, nullptr);
                    flush_sent = true;
                    continue;
                }
                if (packet->stream_index == stream) {
                    const int sent = avcodec_send_packet(codec, packet);
                    av_packet_unref(packet);
                    if (sent < 0 && sent != AVERROR(EAGAIN)) {
                        log::raise<log::code::video_decode_failed>("video_reader::read()", path, ff_error(sent));
                    }
                } else {
                    av_packet_unref(packet);
                }
            }
        }

        video_frame convert() {
            const int w = frame->width, h = frame->height;
            scaler = sws_getCachedContext(scaler, w, h, static_cast<AVPixelFormat>(frame->format), w, h,
                                          AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
            if (!scaler) log::raise<log::code::video_decode_failed>("video_reader::read()", path, "cannot convert the pixel format");

            std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3);
            std::uint8_t* dst[4] = {rgb.data(), nullptr, nullptr, nullptr};
            const int stride[4] = {w * 3, 0, 0, 0};
            sws_scale(scaler, frame->data, frame->linesize, 0, h, dst, stride);

            double seconds = fps > 0.0 ? static_cast<double>(produced) / fps : 0.0;
            if (frame->best_effort_timestamp != AV_NOPTS_VALUE) seconds = static_cast<double>(frame->best_effort_timestamp) * av_q2d(time_base);
#ifdef AV_FRAME_FLAG_KEY
            const bool key = (frame->flags & AV_FRAME_FLAG_KEY) != 0;
#else
            const bool key = frame->key_frame != 0;
#endif
            return video_frame(static_cast<std::size_t>(w), static_cast<std::size_t>(h), pixel_format::rgb24,
                               std::move(rgb), produced++, seconds, key);
        }
    };

    video_reader::video_reader(const std::string& path) : impl_(std::make_unique<impl>()) {
        impl_->path = path;
        const std::string why = impl_->open();
        if (!why.empty()) log::raise<log::code::video_open_failed>("video_reader()", path, why);
    }

    video_reader::~video_reader() = default;
    video_reader::video_reader(video_reader&&) noexcept = default;
    video_reader& video_reader::operator=(video_reader&&) noexcept = default;

    std::size_t video_reader::width() const noexcept { return impl_->width; }
    std::size_t video_reader::height() const noexcept { return impl_->height; }
    double video_reader::fps() const noexcept { return impl_->fps; }
    double video_reader::duration_seconds() const noexcept { return impl_->duration; }
    std::int64_t video_reader::frame_count() const noexcept { return impl_->count; }
    std::int64_t video_reader::frames_read() const noexcept { return impl_->produced; }
    const std::string& video_reader::path() const noexcept { return impl_->path; }

    std::optional<video_frame> video_reader::read() {
        impl& s = *impl_;
        if (!s.next_decoded()) return std::nullopt;
        video_frame out = s.convert();
        av_frame_unref(s.frame);
        return out;
    }

    bool video_reader::skip() {
        impl& s = *impl_;
        if (!s.next_decoded()) return false;
        av_frame_unref(s.frame);
        ++s.produced;
        return true;
    }

    video_options video_reader::encode_options() const {
        const impl& s = *impl_;
        video_options options;
        options.fps = s.fps > 0.0 ? s.fps : options.fps;
        options.width = s.width;
        options.height = s.height;
        options.bitrate = s.bit_rate;
        if (const AVCodec* encoder = avcodec_find_encoder(s.codec_id)) options.codec = encoder->name;
        // Keep the pixel format when it is a plain 8-bit one the encoders take; deeper or exotic formats
        // would make little sense for the 8-bit frames this module handles.
        if (const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(s.pix_fmt)) {
            const int skip_flags = AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_HWACCEL |
                                   AV_PIX_FMT_FLAG_BITSTREAM;
            if (desc->comp[0].depth == 8 && (desc->flags & skip_flags) == 0) options.pix_fmt = desc->name;
        }
        return options;
    }

    video_options read_video_options(const std::string& path) { return video_reader(path).encode_options(); }

    video_frame read_video_frame(const std::string& path, std::int64_t index) {
        if (index < 0) log::raise<log::code::video_frame_index>("read_video_frame()", index, path, std::int64_t{0});
        video_reader reader(path);
        while (auto frame = reader.read()) {
            if (frame->index() == index) return std::move(*frame);
        }
        log::raise<log::code::video_frame_index>("read_video_frame()", index, path, reader.frames_read());
    }
}
