#include <cognitive/log/report.hpp>
#include <cognitive_vision/video/video_frame.hpp>

namespace cognitive::vision::video {
    video_frame::video_frame(std::size_t width, std::size_t height, pixel_format format,
                             std::vector<std::uint8_t> data, std::int64_t index, double timestamp_seconds,
                             bool key_frame)
        : width_(width),
          height_(height),
          format_(format),
          data_(std::move(data)),
          index_(index),
          timestamp_seconds_(timestamp_seconds),
          key_frame_(key_frame) {
        if (width_ == 0 || height_ == 0) log::raise<log::code::image_empty>("video_frame()");
        const std::size_t needed = width_ * height_ * channels_of(format_);
        if (data_.size() != needed) {
            log::raise<log::code::frame_data_size>("video_frame()", data_.size(), width_, height_, to_string(format_), needed);
        }
    }

    video_frame video_frame::from_image(const image& img, std::int64_t index, double timestamp_seconds,
                                        bool key_frame) {
        pixel_format format;
        switch (img.channels()) {
            case 1:  format = pixel_format::gray8; break;
            case 3:  format = pixel_format::rgb24; break;
            case 4:  format = pixel_format::rgba32; break;
            default:
                log::raise<log::code::image_channels>("video_frame::from_image()", img.channels(), "video_frame",
                                                      "1, 3 or 4");
        }
        return video_frame(img.width(), img.height(), format, img.to_u8(), index, timestamp_seconds, key_frame);
    }

    image video_frame::to_image() const { return image::from_u8(data_, height_, width_, channels()); }
}
