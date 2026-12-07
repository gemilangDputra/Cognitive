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
