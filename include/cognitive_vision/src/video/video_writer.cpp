#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/dict.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <cognitive/log/report.hpp>
#include <cognitive_vision/video/video_writer.hpp>
#include "detail/ffmpeg.hpp"

namespace cognitive::vision::video {
    namespace {
        using detail::ff_error;

        AVPixelFormat to_av(pixel_format format) {
            switch (format) {
                case pixel_format::gray8:  return AV_PIX_FMT_GRAY8;
                case pixel_format::rgb24:  return AV_PIX_FMT_RGB24;
                case pixel_format::rgba32: return AV_PIX_FMT_RGBA;
            }
            return AV_PIX_FMT_NONE;
        }

        /// The pixel formats an encoder accepts (empty: the encoder does not say, anything goes).
        std::vector<AVPixelFormat> supported_formats(const AVCodec* encoder) {
            std::vector<AVPixelFormat> out;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 19, 100)
            const void* list = nullptr;
            int count = 0;
            if (avcodec_get_supported_config(nullptr, encoder, AV_CODEC_CONFIG_PIX_FORMAT, 0, &list, &count) >= 0 && list) {
                const auto* formats = static_cast<const AVPixelFormat*>(list);
                for (int i = 0; i < count; ++i) out.push_back(formats[i]);
            }
#else
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
            if (encoder->pix_fmts) {
                for (const AVPixelFormat* p = encoder->pix_fmts; *p != AV_PIX_FMT_NONE; ++p) out.push_back(*p);
            }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif
            return out;
        }

        bool is_yuv(AVPixelFormat format) {
            const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
            return desc && !(desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL)) && desc->nb_components >= 3;
        }

        bool is_full_range_yuv(AVPixelFormat format) {
            const char* name = av_get_pix_fmt_name(format);
            return name && std::strncmp(name, "yuvj", 4) == 0;
        }

        /// Reports the options FFmpeg left unused in `leftover` (the name of the unused entries).
        void warn_unused(AVDictionary*& leftover, const std::string& owner) {
            const AVDictionaryEntry* entry = nullptr;
            while ((entry = av_dict_get(leftover, "", entry, AV_DICT_IGNORE_SUFFIX))) {
                log::warn<log::code::video_option_ignored>("video_writer", owner, entry->key);
            }
            av_dict_free(&leftover);
        }

        [[noreturn]] void bad_option(const char* name, const std::string& why) {
            log::raise<log::code::video_options_invalid>("video_writer()", name, why);
        }
    }

    struct video_writer::impl {
        std::string path;
        video_options opt;
        AVFormatContext* oc = nullptr;
        const AVCodec* enc = nullptr;
        AVCodecContext* ctx = nullptr;
        AVStream* stream = nullptr;
        AVFrame* frame = nullptr;
        AVPacket* packet = nullptr;
        SwsContext* scaler = nullptr;
        AVPixelFormat out_fmt = AV_PIX_FMT_NONE;
        std::size_t width = 0, height = 0;
        std::int64_t count = 0;
        bool io_open = false;
        bool opened = false;     // the encoder is open and the header is written
        bool finished = false;   // the trailer is written

        ~impl() {
            sws_freeContext(scaler);
            av_frame_free(&frame);
            av_packet_free(&packet);
            avcodec_free_context(&ctx);
            if (oc) {
                if (io_open && oc->pb) avio_closep(&oc->pb);
                avformat_free_context(oc);
            }
        }

        void validate() const {
            if (!(opt.fps > 0.0) || !std::isfinite(opt.fps)) bad_option("fps", "it must be greater than 0");
            if (opt.crf && (*opt.crf < 0 || *opt.crf > 63)) bad_option("crf", "it must be between 0 and 63");
            if (opt.qscale && (*opt.qscale < 1 || *opt.qscale > 31)) bad_option("qscale", "it must be between 1 and 31");
            if (opt.bitrate < 0) bad_option("bitrate", "it must not be negative");
            if (opt.gop < 0) bad_option("gop", "it must not be negative");
            if (opt.max_b_frames < -1) bad_option("max_b_frames", "it must be -1 (codec default) or more");
            if (opt.threads < 0) bad_option("threads", "it must not be negative");
            if ((opt.width == 0) != (opt.height == 0)) bad_option("width", "width and height must both be set or both be 0");
            if (opt.width > 65535 || opt.height > 65535) bad_option("width", "the size is too large");
        }

        /// Container, encoder and pixel format: everything that does not need the picture size.
        void prepare() {
            validate();

            const char* format_name = opt.container.empty() ? nullptr : opt.container.c_str();
            if (avformat_alloc_output_context2(&oc, nullptr, format_name, path.c_str()) < 0 || !oc) {
                oc = nullptr;
                bad_option("container", opt.container.empty()
                    ? "the container cannot be told from the extension of '" + path + "'; set video_options::container"
                    : "unknown container '" + opt.container + "'");
            }

            if (opt.codec.empty()) {
                const AVCodecID id = oc->oformat->video_codec;
                if (id == AV_CODEC_ID_NONE) {
                    bad_option("codec", std::string("the container '") + oc->oformat->name +
                                            "' has no default video codec; set video_options::codec");
                }
                enc = avcodec_find_encoder(id);
                if (!enc) log::raise<log::code::video_codec_unknown>("video_writer()", avcodec_get_name(id), path);
            } else {
                enc = avcodec_find_encoder_by_name(opt.codec.c_str());
                if (!enc) {   // a codec name such as "h264" picks the encoder FFmpeg prefers for it
                    if (const AVCodecDescriptor* desc = avcodec_descriptor_get_by_name(opt.codec.c_str())) {
                        enc = avcodec_find_encoder(desc->id);
                    }
                }
                if (!enc) log::raise<log::code::video_codec_unknown>("video_writer()", opt.codec, path);
            }
            if (enc->type != AVMEDIA_TYPE_VIDEO) bad_option("codec", std::string("'") + enc->name + "' is not a video encoder");
            if (avformat_query_codec(oc->oformat, enc->id, FF_COMPLIANCE_NORMAL) == 0) {
                bad_option("codec", std::string("the container '") + oc->oformat->name + "' cannot hold " + enc->name);
            }

            const std::vector<AVPixelFormat> supported = supported_formats(enc);
            const auto accepts = [&](AVPixelFormat f) {
                return supported.empty() || std::find(supported.begin(), supported.end(), f) != supported.end();
            };
            if (!opt.pix_fmt.empty()) {
                out_fmt = av_get_pix_fmt(opt.pix_fmt.c_str());
                if (out_fmt == AV_PIX_FMT_NONE) bad_option("pix_fmt", "unknown pixel format '" + opt.pix_fmt + "'");
                if (!accepts(out_fmt)) bad_option("pix_fmt", std::string("the encoder '") + enc->name + "' cannot encode '" + opt.pix_fmt + "'");
            } else {
                out_fmt = accepts(AV_PIX_FMT_YUV420P) ? AV_PIX_FMT_YUV420P : supported.front();
            }
        }

        /// Opens the encoder and the file for pictures of `w` x `h`.
        void open(std::size_t w, std::size_t h) {
            width = opt.width ? opt.width : w;
            height = opt.height ? opt.height : h;

            const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(out_fmt);
            if (desc) {
                if (width % (std::size_t{1} << desc->log2_chroma_w) != 0)
                    bad_option("width", "the width " + std::to_string(width) + " must be even for pix_fmt " + desc->name);
                if (height % (std::size_t{1} << desc->log2_chroma_h) != 0)
                    bad_option("height", "the height " + std::to_string(height) + " must be even for pix_fmt " + desc->name);
            }

            ctx = avcodec_alloc_context3(enc);
            stream = avformat_new_stream(oc, nullptr);
            packet = av_packet_alloc();
            frame = av_frame_alloc();
            if (!ctx || !stream || !packet || !frame) fail("open", "out of memory");

            const AVRational rate = detail::fps_to_rational(opt.fps);
            ctx->width = static_cast<int>(width);
            ctx->height = static_cast<int>(height);
            ctx->pix_fmt = out_fmt;
            ctx->framerate = rate;
            ctx->time_base = av_inv_q(rate);
            ctx->sample_aspect_ratio = AVRational{1, 1};
            if (opt.gop > 0) ctx->gop_size = opt.gop;
            if (opt.max_b_frames >= 0) ctx->max_b_frames = opt.max_b_frames;
            ctx->thread_count = opt.threads;
            if (is_yuv(out_fmt)) {   // the conversion below is BT.601; say so, so players decode it the same way
                ctx->colorspace = AVCOL_SPC_SMPTE170M;
                ctx->color_primaries = AVCOL_PRI_SMPTE170M;
                ctx->color_trc = AVCOL_TRC_SMPTE170M;
                ctx->color_range = is_full_range_yuv(out_fmt) ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
            }
            if (oc->oformat->flags & AVFMT_GLOBALHEADER) ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

            AVDictionary* codec_dict = nullptr;
            const bool has_crf = ctx->priv_data && av_opt_find(ctx->priv_data, "crf", nullptr, 0, 0);
            if (opt.crf && has_crf) {
                av_dict_set_int(&codec_dict, "crf", *opt.crf, 0);
                ctx->bit_rate = 0;
            } else {
                if (opt.crf) log::warn<log::code::video_option_ignored>("video_writer", enc->name, "crf");
                if (opt.bitrate > 0) {
                    ctx->bit_rate = opt.bitrate;
                } else if (opt.qscale || !has_crf) {
                    const int q = opt.qscale.value_or(4);
                    ctx->flags |= AV_CODEC_FLAG_QSCALE;
                    ctx->global_quality = FF_QP2LAMBDA * q;
                } else {
                    ctx->bit_rate = 0;   // no fixed bit rate: the encoder's own default quality
                }
            }
            if (opt.qscale && has_crf && opt.crf) log::warn<log::code::video_option_ignored>("video_writer", enc->name, "qscale");
            if (!opt.preset.empty()) av_dict_set(&codec_dict, "preset", opt.preset.c_str(), 0);
            if (!opt.tune.empty()) av_dict_set(&codec_dict, "tune", opt.tune.c_str(), 0);
            if (!opt.profile.empty()) av_dict_set(&codec_dict, "profile", opt.profile.c_str(), 0);
            for (const auto& [key, value] : opt.codec_options) av_dict_set(&codec_dict, key.c_str(), value.c_str(), 0);

            int rc = avcodec_open2(ctx, enc, &codec_dict);
            if (rc < 0) {
                av_dict_free(&codec_dict);
                fail("open", std::string("cannot open the encoder '") + enc->name + "': " + ff_error(rc));
            }
            warn_unused(codec_dict, enc->name);

            rc = avcodec_parameters_from_context(stream->codecpar, ctx);
            if (rc < 0) fail("open", ff_error(rc));
            stream->time_base = ctx->time_base;
            stream->avg_frame_rate = rate;

            if (!(oc->oformat->flags & AVFMT_NOFILE)) {
                rc = avio_open(&oc->pb, path.c_str(), AVIO_FLAG_WRITE);
                if (rc < 0) fail("open", ff_error(rc));
                io_open = true;
            }

            AVDictionary* mux_dict = nullptr;
            for (const auto& [key, value] : opt.container_options) av_dict_set(&mux_dict, key.c_str(), value.c_str(), 0);
            rc = avformat_write_header(oc, &mux_dict);
            if (rc < 0) {
                av_dict_free(&mux_dict);
                fail("open", ff_error(rc));
            }
            warn_unused(mux_dict, oc->oformat->name);

            frame->format = out_fmt;
            frame->width = ctx->width;
            frame->height = ctx->height;
            rc = av_frame_get_buffer(frame, 0);
            if (rc < 0) fail("open", ff_error(rc));
            opened = true;
        }

        [[noreturn]] void fail(const char* where, const std::string& why) const {
            log::raise<log::code::video_encode_failed>(std::string("video_writer::") + where + "()", path, why);
        }

        /// Sends one frame (or the end marker when `f` is null) and writes the packets that come out.
        void encode(AVFrame* f, const char* where) {
            int rc = avcodec_send_frame(ctx, f);
            if (rc < 0) fail(where, ff_error(rc));
            for (;;) {
                rc = avcodec_receive_packet(ctx, packet);
                if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) return;
                if (rc < 0) fail(where, ff_error(rc));
                av_packet_rescale_ts(packet, ctx->time_base, stream->time_base);
                packet->stream_index = stream->index;
                rc = av_interleaved_write_frame(oc, packet);   // takes over and clears the packet
                if (rc < 0) fail(where, ff_error(rc));
            }
        }

        void write(const video_frame& f) {
            if (finished) fail("write", "the writer is already closed");
            if (!opened) open(f.width(), f.height());
            if (f.width() != width || f.height() != height) {
                if (!opt.width) {
                    log::raise<log::code::video_frame_size>("video_writer::write()", count, f.width(), f.height(),
                                                            path, width, height);
                }
            }

            const AVPixelFormat in_fmt = to_av(f.format());
            scaler = sws_getCachedContext(scaler, static_cast<int>(f.width()), static_cast<int>(f.height()), in_fmt,
                                          static_cast<int>(width), static_cast<int>(height), out_fmt, SWS_BICUBIC,
                                          nullptr, nullptr, nullptr);
            if (!scaler) fail("write", "cannot convert the pixel format");

            int rc = av_frame_make_writable(frame);
            if (rc < 0) fail("write", ff_error(rc));
            const std::uint8_t* src[4] = {f.data().data(), nullptr, nullptr, nullptr};
            const int stride[4] = {static_cast<int>(f.width() * f.channels()), 0, 0, 0};
            sws_scale(scaler, src, stride, 0, static_cast<int>(f.height()), frame->data, frame->linesize);
            frame->pts = count;
            encode(frame, "write");
            ++count;
        }

        void finish() {
            if (!opened || finished) return;
            encode(nullptr, "close");
            const int rc = av_write_trailer(oc);
            finished = true;
            if (io_open) {
                avio_closep(&oc->pb);
                io_open = false;
            }
            if (rc < 0) fail("close", ff_error(rc));
        }
    };

    video_writer::video_writer(const std::string& path, const video_options& options) : impl_(std::make_unique<impl>()) {
        impl_->path = path;
        impl_->opt = options;
        impl_->prepare();
    }

    video_writer::~video_writer() {
        if (!impl_) return;
        try { impl_->finish(); } catch (...) {}
    }
    video_writer::video_writer(video_writer&&) noexcept = default;
    video_writer& video_writer::operator=(video_writer&& other) noexcept {
        if (this != &other) {
            if (impl_) { try { impl_->finish(); } catch (...) {} }
            impl_ = std::move(other.impl_);
        }
        return *this;
    }

    void video_writer::write(const video_frame& frame) { impl_->write(frame); }
    void video_writer::write(const image& picture) { impl_->write(video_frame::from_image(picture)); }

    void video_writer::close() {
        if (impl_->finished) return;
        if (impl_->count == 0) log::raise<log::code::video_frames_empty>("video_writer::close()", impl_->path);
        impl_->finish();
    }

    std::int64_t video_writer::frames_written() const noexcept { return impl_->count; }
    std::size_t video_writer::width() const noexcept { return impl_->width ? impl_->width : impl_->opt.width; }
    std::size_t video_writer::height() const noexcept { return impl_->height ? impl_->height : impl_->opt.height; }
    const std::string& video_writer::path() const noexcept { return impl_->path; }
    const video_options& video_writer::options() const noexcept { return impl_->opt; }
}
