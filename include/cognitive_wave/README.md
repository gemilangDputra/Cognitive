# Cognitive Wave

Signals, signal generators, signal operations and audio files for Cognitive. The samples are a `cognitive::tensor<float>`; files are read and written with [libsndfile](https://libsndfile.github.io/libsndfile/).

- [Requirements and build](#requirements-and-build)
- [Quick start](#quick-start)
- [The signal](#the-signal)
- [Generators](#generators)
- [Operations](#operations)
- [Audio files](#audio-files)
- [Errors and warnings](#errors-and-warnings)

## Requirements and build

The module is off by default. When it is on, **libsndfile is required**; the core library never needs it.

```bash
cmake -S . -B build -DCOGNITIVE_USE_WAVE=ON
cmake --build build
# or
./build.sh --use-dependency wave
```

| Need | Option |
| --- | --- |
| Install libsndfile with the package manager | `-DCOGNITIVE_TRY_INSTALL_SNDFILE=ON` |
| Build libsndfile from git | `-DCOGNITIVE_FORCE_INSTALL_SNDFILE=ON` |
| Use your own copy | `-DCOGNITIVE_SNDFILE_ROOT=<path>` |
| Separate dependency directory | `-DCOGNITIVE_WAVE_DEPENDENCY_DIR=<dir>` |

A libsndfile built from git supports FLAC, Vorbis and Opus only when their development packages are installed, and MP3 only when mpg123 and LAME are.

```cmake
target_link_libraries(my_app PRIVATE cognitive::wave)
```

## Quick start

```cpp
#include <cognitive_wave/cognitive_wave.hpp>   // or one header per operation

namespace wave = cognitive::wave;

int main() {
    auto tone  = wave::sine_wave(440.0, 1.0, {.amplitude = 0.6f});   // 440 Hz, 1 s
    auto noise = wave::white_noises(0.5, {.amplitude = 0.1f, .seed = 42});

    auto out = tone.mix(noise).window(wave::window_type::hann).normalize(0.9f);
    wave::save_audio(out, "demo.wav");

    auto back = wave::load_audio("demo.wav");
}
```

## The signal

`wave::signal` holds a tensor of shape `(frames, channels)` (mono is `(frames, 1)`), a sample rate and `signal_metadata` (title, artist, album, comment, date). Samples are nominally in `[-1, 1]`.

```cpp
wave::signal s(48000, 2, 48000);                  // silence: frames, channels, sample rate
auto t = wave::signal::from_tensor(samples, 8000); // (frames) or (frames, channels), shared
auto u = wave::signal::from_samples(interleaved, 8000, 2);   // copied

s.data();        // tensor handle: tensor mathematics, writes reach the signal
s.channel(1);    // view of one channel
s.clone();       // deep copy (a plain copy shares the samples)
```

`frames()`, `channels()`, `size()`, `sample_rate()`, `duration()`, `peak()`, `at(frame, channel)`, `to_vector()` and `metadata()` describe and read it. A signal is never empty. Operations do not record autograd gradients.

`<csignal>` declares `::signal`, so prefer `namespace wave = cognitive::wave;` over `using namespace cognitive::wave;`.

## Generators

Durations are in seconds, frequencies in Hz, positions in frames.

| Function | Result | Options |
| --- | --- | --- |
| `sine_wave(f, d)`, `cosine_wave(f, d)` | `A sin`, `A cos` | `periodic_options`: `sample_rate`, `amplitude`, `phase` (radians), `channels` |
| `square_wave(f, d)` | `+A` then `-A` | `periodic_options` |
| `sawtooth_wave(f, d)` | rises from `-A` to `+A` | `periodic_options` |
| `triangle_wave(f, d)` | `-A` → `+A` → `-A` | `periodic_options` |
| `pulse_wave(f, d, duty)` | `A` for the first `duty` of each period, else 0 | `periodic_options` |
| `impulse(d, position)` | `A` at one frame | `discrete_options`: `sample_rate`, `amplitude`, `channels` |
| `step_signal(d, start)` | 0, then `A` | `discrete_options` |
| `ramp_signal(d, start)` | 0, then linear up to `A` | `discrete_options` |
| `white_noises(d)` | uniform in `[-A, A]`, independent per channel | `noise_options`: also `seed` |

The waveforms are ideal, not band limited: square, sawtooth and pulse alias at high frequencies.

## Operations

Each is a free function and a member. All return a new signal; `_inplace` writes into the samples.

| Operation | Meaning | In place |
| --- | --- | --- |
| `normalize(peak = 1)` | scale so the largest absolute sample is `peak` | yes |
| `rescale(new_min, new_max)` | map `[min, max]` linearly onto the new range | yes |
| `shift(offset, fill = 0)` | positive delays, negative advances; same length | yes |
| `reverse()` | backwards in time | yes |
| `window(type = hann)` | `rectangular`, `hann`, `hamming`, `blackman`, `bartlett` | yes |
| `pad(before, after, value = 0)` | longer signal | no |
| `crop(start, length)` | part of the signal, copied | no |
| `mix(other, gain, other_gain)` | weighted sum; same sample rate; mono spreads to all channels; not clipped | no |

`window_values(type, length)` gives the window itself as a tensor.

## Audio files

```cpp
wave::save_audio(s, "a.flac", {.samples = wave::sample_format::pcm_24});
wave::save_audio(s, "a.ogg",  {.quality = 0.8});

wave::audio_decoder in("long.wav");               // block by block
wave::audio_encoder out("copy.wav", in.info().sample_rate, in.info().channels, {}, in.metadata());
while (auto block = in.read(4096)) out.write(*block);
out.close();
```

| Extension | Encoding with `sample_format::automatic` |
| --- | --- |
| `.wav` `.aif` `.aiff` `.au` `.caf` `.flac` | 16-bit PCM |
| `.ogg` | Vorbis |
| `.opus` | Opus (8, 12, 16, 24 or 48 kHz) |
| `.mp3` | MPEG layer III |

`quality` (0 to 1) applies to the lossy formats. Every encoding except float PCM clips to `[-1, 1]`. Metadata support depends on the format.

## Errors and warnings

| Code | Meaning |
| --- | --- |
| E1201–E1203 | empty signal, sample rate 0, wrong tensor shape |
| E1204, E1205 | invalid parameter, region outside the signal |
| E1206, E1207 | sample rates or channel counts do not fit |
| E1208 | NaN or infinite sample |
| E1209–E1212 | cannot open, unsupported format, decode or encode failed |
| W1251–W1253 | above half the sample rate, silent or constant signal, clipping |
