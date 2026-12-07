#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image.h>
#include <stb_image_write.h>

#include <cognitive/log/report.hpp>
#include <cognitive_vision/image/io.hpp>

namespace cognitive::vision {
    image load_image(const std::string& path, std::size_t channels) {
        if (channels != 0 && channels != 1 && channels != 3 && channels != 4) {
            log::raise<log::code::image_channels>("load_image()", channels, "load_image", "0, 1, 3 or 4");
        }
        int w = 0, h = 0, n = 0;
        unsigned char* bytes = stbi_load(path.c_str(), &w, &h, &n, static_cast<int>(channels));
        if (!bytes) {
            const char* why = stbi_failure_reason();
            log::raise<log::code::image_load_failed>("load_image()", path, why ? why : "unknown error");
        }
        std::size_t out_channels = channels != 0 ? channels : static_cast<std::size_t>(n);
        if (channels == 0 && n == 2) {   // gray + alpha: this library has no 2-channel pictures
            stbi_image_free(bytes);
            bytes = stbi_load(path.c_str(), &w, &h, &n, 4);
            if (!bytes) log::raise<log::code::image_load_failed>("load_image()", path, "cannot expand gray+alpha");
            out_channels = 4;
        }
        const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * out_channels;
        image out = image::from_u8(std::span<const std::uint8_t>(bytes, count), static_cast<std::size_t>(h),
                                   static_cast<std::size_t>(w), out_channels);
        stbi_image_free(bytes);
        return out;
    }

    void save_image(const image& img, const std::string& path, int jpeg_quality) {
        if (img.channels() != 1 && img.channels() != 3 && img.channels() != 4) {
            log::raise<log::code::image_channels>("save_image()", img.channels(), "save_image", "1, 3 or 4");
        }
        std::string ext = std::filesystem::path(path).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) { return std::tolower(ch); });

        const std::vector<std::uint8_t> bytes = img.to_u8();
        const int w = static_cast<int>(img.width()), h = static_cast<int>(img.height());
        const int c = static_cast<int>(img.channels());

        int ok = 0;
        if (ext == ".png")                       ok = stbi_write_png(path.c_str(), w, h, c, bytes.data(), w * c);
        else if (ext == ".jpg" || ext == ".jpeg") ok = stbi_write_jpg(path.c_str(), w, h, c, bytes.data(),
                                                                      std::clamp(jpeg_quality, 1, 100));
        else if (ext == ".bmp")                  ok = stbi_write_bmp(path.c_str(), w, h, c, bytes.data());
        else if (ext == ".tga")                  ok = stbi_write_tga(path.c_str(), w, h, c, bytes.data());
        else log::raise<log::code::image_format>("save_image()", ext.empty() ? std::string("(none)") : ext);

        if (!ok) log::raise<log::code::image_save_failed>("save_image()", path, "the file could not be written");
    }
}
