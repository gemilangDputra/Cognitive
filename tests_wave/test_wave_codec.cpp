#include <cstdio>
#include <stdexcept>
#include <string>

#include <cognitive_wave/codec/decoder.hpp>
#include <cognitive_wave/codec/encoder.hpp>
#include <cognitive_wave/generation/periodic.hpp>

#include "wave_check.hpp"

using namespace cognitive;

int main() {
    auto tone = wave::sine_wave(440, 1.0, {.sample_rate = 48000, .amplitude = 0.5f, .channels = 2});
    tone.metadata().title = "A4";

    // Lossless round trips.
    for (const std::string name : {"rt.wav", "rt.flac", "rt.aiff", "rt.au", "rt.caf"}) {
        wave::save_audio(tone, name);
        const auto back = wave::load_audio(name);
        CHECK(back.sample_rate() == 48000 && back.channels() == 2);
        CHECK(near(back, tone.to_vector(), 1e-4f));
        std::remove(name.c_str());
    }

    wave::save_audio(tone, "f.wav", {.samples = wave::sample_format::float32});
    const auto exact = wave::load_audio("f.wav");
    CHECK(exact.to_vector() == tone.to_vector());
    CHECK(exact.metadata().title == "A4");

    // Lossy: compare the shape of the result, not the samples.
    for (const std::string name : {"l.ogg", "l.opus", "l.mp3"}) {
        try {
            wave::save_audio(tone, name, {.quality = 0.8});
        } catch (const std::invalid_argument&) {
            std::cout << name << ": not supported by this libsndfile, skipped\n";
            continue;
        }
        const auto back = wave::load_audio(name);
        CHECK(back.channels() == 2 && back.sample_rate() == 48000);
        CHECK(back.frames() > 40000);
        CHECK(back.peak() > 0.4f && back.peak() < 0.7f);
        std::remove(name.c_str());
    }

    // Block by block.
    {
        wave::audio_encoder out("b.wav", 48000, 2);
        out.write(tone);
        out.write(tone);
        out.close();
        out.close();
        CHECK_THROWS(out.write(tone), std::runtime_error);
    }
    wave::audio_decoder in("b.wav");
    CHECK(in.info().frames == 96000 && in.info().channels == 2);
    std::size_t total = 0, blocks = 0;
    while (auto block = in.read(10000)) { total += block->frames(); ++blocks; }
    CHECK(total == 96000 && blocks == 10);
    CHECK_THROWS(in.read_all(), std::invalid_argument);

    CHECK_THROWS(wave::load_audio("does-not-exist.wav"), std::runtime_error);
    CHECK_THROWS(wave::save_audio(tone, "x.unknown"), std::invalid_argument);
    CHECK_THROWS(wave::save_audio(tone, "x.flac", {.samples = wave::sample_format::float32}), std::invalid_argument);
    CHECK_THROWS(wave::save_audio(tone, "x.ogg", {.samples = wave::sample_format::pcm_16}), std::invalid_argument);
    CHECK_THROWS(wave::save_audio(tone, "x.ogg", {.quality = 2.0}), std::invalid_argument);
    CHECK_THROWS(wave::save_audio(tone, "no-such-dir/x.wav"), std::runtime_error);
    std::remove("f.wav");
    std::remove("b.wav");
    return test::exit_code();
}
