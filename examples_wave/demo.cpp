// Generates a short sound, shapes it, writes it and reads it back.

#include <iostream>

#include <cognitive_wave/cognitive_wave.hpp>

int main() {
    namespace wave = cognitive::wave;

    const auto tone = wave::sine_wave(440.0, 1.0, {.amplitude = 0.6f});
    const auto noise = wave::white_noises(0.5, {.amplitude = 0.1f, .seed = 42});

    auto out = tone.mix(noise).window(wave::window_type::hann).normalize(0.9f);
    out.metadata().title = "cognitive_wave demo";
    wave::save_audio(out, "demo.wav");

    const auto back = wave::load_audio("demo.wav");
    std::cout << back.frames() << " frames, " << back.channels() << " channel(s), "
              << back.sample_rate() << " Hz, peak " << back.peak() << "\n";
}
