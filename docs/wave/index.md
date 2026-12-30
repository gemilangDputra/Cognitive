# Wave Module

Sampled audio and audio files. Enable with `-DCOGNITIVE_USE_WAVE=ON` and link `cognitive::wave`. Requires libsndfile. Namespace: `cognitive::wave`. Umbrella header: `<cognitive_wave/cognitive_wave.hpp>`.

- [Signal](signal.md): the data type
- [Generation](generation.md): **create** new signals
- [Processing](processing.md): **transform** existing signals
- [Codec](codec.md): read and write audio files

Do not write `using namespace cognitive::wave;`: `<csignal>` declares `::signal`. Write `wave::signal`.

```cpp
#include <cognitive_wave/cognitive_wave.hpp>
namespace wave = cognitive::wave;

auto tone = wave::sine_wave(440.0, 1.0, {.amplitude = 0.6f});   // generate
auto out = tone.window(wave::window_type::hann).normalize(0.9f); // process
wave::save_audio(out, "tone.wav");                               // encode
```
