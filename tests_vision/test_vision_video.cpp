#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image/io.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/video/pixel_format.hpp>
#include <cognitive_vision/video/video_frame.hpp>
#include <cognitive_vision/video/video_reader.hpp>
#include <cognitive_vision/video/video_options.hpp>
#include <cognitive_vision/video/video_writer.hpp>
#include <cognitive_vision/video/load_options.hpp>
#include <cognitive_vision/video/io.hpp>

using namespace vt;
using namespace cognitive::vision::filter;
using namespace cognitive::vision::edge;
using namespace cognitive::vision::video;

int main() {
    // ---- video_frame ------------------------------------------------------------------
    std::vector<std::uint8_t> rgb = {255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30};   // 2x2
    const video_frame frame(2, 2, pixel_format::rgb24, rgb, 5, 0.25, true);
    CHECK_EQ(frame.width(), std::size_t{2});
    CHECK_EQ(frame.height(), std::size_t{2});
    CHECK_EQ(frame.channels(), std::size_t{3});
    CHECK(frame.format() == pixel_format::rgb24);
    CHECK_EQ(frame.index(), std::int64_t{5});
    CHECK_NEAR(frame.timestamp_seconds(), 0.25, 0.0);
    CHECK(frame.is_key_frame());
    CHECK_EQ(frame.data().size(), std::size_t{12});

    const image picture = frame.to_image();   // the picture of the frame as ::image
    CHECK_EQ(picture.height(), std::size_t{2});
    CHECK_EQ(picture.width(), std::size_t{2});
    CHECK_EQ(picture.channels(), std::size_t{3});
    CHECK_EQ(picture.at(0, 0, 0), 255.0f);
    CHECK_EQ(picture.at(0, 1, 1), 255.0f);
    CHECK_EQ(picture.at(1, 0, 2), 255.0f);
    CHECK_EQ(picture.at(1, 1, 1), 20.0f);

    CHECK_EQ(video_frame(2, 1, pixel_format::gray8, {7, 9}).to_image().channels(), std::size_t{1});
    CHECK_EQ(video_frame(1, 1, pixel_format::rgba32, {1, 2, 3, 4}).to_image().at(0, 0, 3), 4.0f);
    CHECK_EQ(channels_of(pixel_format::rgba32), std::size_t{4});
    CHECK(to_string(pixel_format::gray8) == "gray8");

    CHECK_THROWS(video_frame(2, 2, pixel_format::rgb24, {1, 2, 3}), std::invalid_argument);   // wrong byte count
    CHECK_THROWS(video_frame(0, 2, pixel_format::gray8, {}), std::invalid_argument);

    // image -> frame -> image
    const image source = pattern(4, 5);
    const video_frame packed = video_frame::from_image(source, 2, 0.5);
    CHECK(packed.format() == pixel_format::rgb24);
    CHECK_EQ(packed.index(), std::int64_t{2});
    CHECK_NEAR(max_diff(packed.to_image(), source), 0.0, 0.0);
    CHECK(video_frame::from_image(image(2, 2, 1)).format() == pixel_format::gray8);
    CHECK(video_frame::from_image(image(2, 2, 4)).format() == pixel_format::rgba32);
    CHECK_THROWS(video_frame::from_image(image(2, 2, 2)), std::invalid_argument);

    // a frame goes straight into the image functions
    const image edges = canny(gaussian_blur(frame.to_image(), 3, 1.0), 50, 150);
    CHECK_EQ(edges.height(), std::size_t{2});

    // ---- video_reader -----------------------------------------------------------------
    CHECK_THROWS(video_reader("/nonexistent/clip.mp4"), std::runtime_error);

    // ---- video_options / save_video / load_video / video_writer ------------------------
    // No ffmpeg command line needed: the clips are made by the writer itself (mpeg4 is built into FFmpeg).
    {
        const video_options defaults;
        CHECK_NEAR(defaults.fps, 30.0, 0.0);
        CHECK(!defaults.crf.has_value());
        CHECK(defaults == video_options{});
        const video_options custom{.codec = "libx264", .fps = 24.0, .crf = 18, .preset = "slow",
                                   .codec_options = {{"x264-params", "keyint=48"}}};
        CHECK(!(custom == defaults));
        const std::string line = to_string(custom);
        CHECK(line.find("codec=libx264") != std::string::npos);
        CHECK(line.find("crf=18") != std::string::npos);
        CHECK(line.find("keyint=48") != std::string::npos);

        const auto dir = std::filesystem::temp_directory_path() / "cognitive_vision_test_video_io";
        std::filesystem::create_directories(dir);
        const std::string path = (dir / "made.avi").string();

        // a smooth picture that changes with the frame number: lossy codecs keep it close
        const auto smooth = [](std::size_t i) {
            image out(48, 64, 3);
            for (std::size_t y = 0; y < 48; ++y)
                for (std::size_t x = 0; x < 64; ++x) {
                    out.data()(y, x, 0) = static_cast<float>(x * 3);
                    out.data()(y, x, 1) = static_cast<float>(y * 4);
                    out.data()(y, x, 2) = static_cast<float>(40 + 15 * i);
                }
            return out;
        };
        const auto mean_diff = [](const image& a, const image& b) {
            double sum = 0.0;
            for (std::size_t y = 0; y < a.height(); ++y)
                for (std::size_t x = 0; x < a.width(); ++x)
                    for (std::size_t c = 0; c < 3; ++c) sum += std::fabs(a.at(y, x, c) - b.at(y, x, c));
            return sum / static_cast<double>(a.height() * a.width() * 3);
        };

        std::vector<image> pictures;
        for (std::size_t i = 0; i < 12; ++i) pictures.push_back(smooth(i));
        save_video(pictures, path, {.codec = "mpeg4", .fps = 12.0, .qscale = 2});
        CHECK(std::filesystem::exists(path));

        {   // the file reads back with the settings it was written with
            video_reader reader(path);
            CHECK_EQ(reader.width(), std::size_t{64});
            CHECK_EQ(reader.height(), std::size_t{48});
            CHECK_NEAR(reader.fps(), 12.0, 1e-6);
            const video_options source = reader.encode_options();   // options of a reader, for encoding
            CHECK_NEAR(source.fps, 12.0, 1e-6);
            CHECK_EQ(source.width, std::size_t{64});
            CHECK_EQ(source.height, std::size_t{48});
            CHECK(source.codec == "mpeg4");
            CHECK(!source.crf.has_value());
            CHECK_NEAR(read_video_options(path).fps, 12.0, 1e-6);
        }

        const std::vector<video_frame> all = load_video(path);
        CHECK_EQ(all.size(), std::size_t{12});
        for (std::size_t i = 0; i < all.size(); ++i) {
            CHECK_EQ(all[i].index(), static_cast<std::int64_t>(i));
            CHECK(mean_diff(all[i].to_image(), pictures[i]) < 8.0);
        }

        // only the frames asked for
        const auto part = load_video(path, {.first = 2, .count = 3, .step = 4});
        CHECK_EQ(part.size(), std::size_t{3});
        CHECK_EQ(part[0].index(), std::int64_t{2});
        CHECK_EQ(part[1].index(), std::int64_t{6});
        CHECK_EQ(part[2].index(), std::int64_t{10});
        CHECK_EQ(load_video(path, {.first = 10}).size(), std::size_t{2});
        CHECK_EQ(load_video(path, {.count = 0}).size(), std::size_t{0});
        CHECK_THROWS(load_video(path, {.first = 50}), std::out_of_range);
        CHECK_THROWS(load_video(path, {.first = -1}), std::invalid_argument);
        CHECK_THROWS(load_video(path, {.step = 0}), std::invalid_argument);
        CHECK_THROWS(load_video(path, {.count = -2}), std::invalid_argument);

        {   // skip() drops a frame without converting it, and counts it
            video_reader reader(path);
            CHECK(reader.skip());
            CHECK_EQ(reader.frames_read(), std::int64_t{1});
            CHECK_EQ(reader.read()->index(), std::int64_t{1});
        }

        // frames in, frames out; the source's options with another quality, size and container
        video_options again = video_reader(path).encode_options();
        again.qscale = 5;
        again.width = 32;
        again.height = 24;
        again.container = "matroska";
        const std::string other = (dir / "again.mkv").string();
        save_video(all, other, again);
        const auto small = load_video(other);
        CHECK_EQ(small.size(), std::size_t{12});
        CHECK_EQ(small[0].width(), std::size_t{32});
        CHECK_EQ(small[0].height(), std::size_t{24});

        {   // video_writer: frame by frame, pictures and frames
            video_writer writer((dir / "streamed.avi").string(), {.codec = "mpeg4", .fps = 25.0});
            CHECK_EQ(writer.frames_written(), std::int64_t{0});
            CHECK_EQ(writer.width(), std::size_t{0});
            writer.write(pictures[0]);
            writer.write(all[1]);
            CHECK_EQ(writer.frames_written(), std::int64_t{2});
            CHECK_EQ(writer.width(), std::size_t{64});
            CHECK_THROWS(writer.write(image::full(10, 10, 3, 0.0f)), std::invalid_argument);   // other size
            writer.close();
            writer.close();   // again: nothing
            CHECK_THROWS(writer.write(pictures[0]), std::runtime_error);
        }
        CHECK_EQ(load_video((dir / "streamed.avi").string()).size(), std::size_t{2});

        // gray pictures work too
        save_video(std::vector<image>{image::full(16, 16, 1, 100.0f), image::full(16, 16, 1, 120.0f)},
                   (dir / "gray.avi").string(), {.codec = "mpeg4"});
        CHECK_EQ(load_video((dir / "gray.avi").string()).size(), std::size_t{2});

        {   // H.264 with crf, when this FFmpeg has libx264: a lower crf gives a bigger, closer file
            const std::string good = (dir / "crf10.mp4").string(), poor = (dir / "crf40.mp4").string();
            try {
                save_video(pictures, good, {.codec = "libx264", .fps = 12.0, .crf = 10, .preset = "ultrafast",
                                            .container_options = {{"movflags", "+faststart"}}});
                save_video(pictures, poor, {.codec = "libx264", .fps = 12.0, .crf = 40, .preset = "ultrafast"});
                CHECK(std::filesystem::file_size(good) > std::filesystem::file_size(poor));
                const auto decoded = load_video(good);
                CHECK_EQ(decoded.size(), std::size_t{12});
                CHECK(mean_diff(decoded[5].to_image(), pictures[5]) < 8.0);
                CHECK(video_reader(good).encode_options().codec == "libx264");
            } catch (const std::invalid_argument&) {
                std::cout << "libx264 is not available in this FFmpeg: skipping the crf test\n";
            }
        }

        // errors
        const std::string bad = (dir / "bad.avi").string();
        CHECK_THROWS(save_video(std::vector<image>{}, bad), std::invalid_argument);                  // no frame
        CHECK_THROWS(save_video(pictures, bad, {.fps = 0.0}), std::invalid_argument);
        CHECK_THROWS(save_video(pictures, bad, {.crf = 99}), std::invalid_argument);
        CHECK_THROWS(save_video(pictures, bad, {.qscale = 0}), std::invalid_argument);
        CHECK_THROWS(save_video(pictures, bad, {.width = 32}), std::invalid_argument);               // height missing
        CHECK_THROWS(save_video(pictures, bad, {.codec = "no_such_codec"}), std::invalid_argument);
        CHECK_THROWS(save_video(pictures, bad, {.codec = "mpeg4", .pix_fmt = "nonsense"}), std::invalid_argument);
        CHECK_THROWS(save_video(pictures, (dir / "x.unknown_ext").string()), std::invalid_argument);   // container
        CHECK_THROWS(save_video(std::vector<image>{image::full(15, 15, 3, 1.0f)}, bad, {.codec = "mpeg4"}),
                     std::invalid_argument);                                                         // odd size, yuv420p
        CHECK_THROWS(save_video(std::vector<image>{image(4, 4, 2)}, bad, {.codec = "mpeg4"}), std::invalid_argument);
        CHECK_THROWS(save_video(pictures, "/nonexistent/dir/out.avi", {.codec = "mpeg4"}), std::runtime_error);
        CHECK_THROWS(video_writer(bad).close(), std::invalid_argument);                              // nothing written

        std::filesystem::remove_all(dir);
    }

    if (!cognitive::vision::config::has_ffmpeg_cli) {
        std::cout << "ffmpeg command line not available: skipping the decoding test\n";
        return test::exit_code();
    }
    const auto dir = std::filesystem::temp_directory_path() / "cognitive_vision_test_video";
    std::filesystem::create_directories(dir);
    const std::string clip = (dir / "clip.avi").string();
    const std::string command = "ffmpeg -loglevel error -y -f lavfi -i testsrc=size=64x48:rate=10:duration=1 "
                                "-c:v mpeg4 -q:v 2 \"" + clip + "\"";
    if (std::system(command.c_str()) != 0 || !std::filesystem::exists(clip)) {
        std::cout << "ffmpeg could not create a test clip: skipping the decoding test\n";
        std::filesystem::remove_all(dir);
        return test::exit_code();
    }

    {
        video_reader reader(clip);
        CHECK_EQ(reader.width(), std::size_t{64});
        CHECK_EQ(reader.height(), std::size_t{48});
        CHECK_NEAR(reader.fps(), 10.0, 1e-6);
        CHECK_NEAR(reader.duration_seconds(), 1.0, 0.2);
        CHECK_EQ(reader.frames_read(), std::int64_t{0});

        std::int64_t count = 0;
        double last_time = -1.0;
        bool something_visible = false;
        while (auto next = reader.read()) {
            CHECK_EQ(next->index(), count);
            CHECK_EQ(next->width(), std::size_t{64});
            CHECK_EQ(next->height(), std::size_t{48});
            CHECK(next->format() == pixel_format::rgb24);
            CHECK(next->timestamp_seconds() > last_time);
            last_time = next->timestamp_seconds();
            if (count == 0) {
                CHECK(next->is_key_frame());
                const image first = next->to_image();
                CHECK_EQ(first.channels(), std::size_t{3});
                something_visible = first.data().max().item() > 100.0f;
            }
            ++count;
        }
        CHECK_EQ(count, std::int64_t{10});
        CHECK_EQ(reader.frames_read(), std::int64_t{10});
        CHECK(something_visible);
        CHECK(!reader.read().has_value());   // stays at the end

        video_reader moved = std::move(reader);   // the reader can be moved
        CHECK_EQ(moved.width(), std::size_t{64});
    }

    const video_frame third = read_video_frame(clip, 3);
    CHECK_EQ(third.index(), std::int64_t{3});
    CHECK_NEAR(third.timestamp_seconds(), 0.3, 0.02);
    CHECK_EQ(third.to_image().height(), std::size_t{48});
    CHECK_THROWS(read_video_frame(clip, 100), std::out_of_range);
    CHECK_THROWS(read_video_frame(clip, -1), std::out_of_range);

    // frame -> image -> processing -> image file
    const image processed = canny(gaussian_blur(third.to_image(), 3, 1.0), 50, 150);
    CHECK_EQ(processed.width(), std::size_t{64});
    CHECK(count_value(processed, 255.0f) > 0);
    save_image(processed, (dir / "edges.png").string());
    CHECK(std::filesystem::exists(dir / "edges.png"));

    // not a video
    const std::string text = (dir / "text.avi").string();
    { std::FILE* f = std::fopen(text.c_str(), "w"); if (f) { std::fputs("not a video", f); std::fclose(f); } }
    CHECK_THROWS(video_reader(text), std::runtime_error);

    std::filesystem::remove_all(dir);
    return test::exit_code();
}
