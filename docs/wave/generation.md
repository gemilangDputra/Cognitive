# Signal Generation

Headers: `<cognitive_wave/generation/*.hpp>`. Durations are in seconds, frequencies in Hz.

## Periodic waveforms

```cpp
signal sine_wave(double frequency, double duration, const periodic_options& options = {});
signal cosine_wave(double frequency, double duration, const periodic_options& options = {});
signal square_wave(double frequency, double duration, const periodic_options& options = {});
signal sawtooth_wave(double frequency, double duration, const periodic_options& options = {});
signal triangle_wave(double frequency, double duration, const periodic_options& options = {});
signal pulse_wave(double frequency, double duration, double duty = 0.5, const periodic_options& options = {});
```

`periodic_options`: `sample_rate` (44100), `amplitude` (1), `phase` (radians, 0), `channels` (1).

With `p = frac(frequency * t + phase / 2π)` and amplitude `A`:

| Wave | Value |
|---|---|
| sine, cosine | `A sin(2πp)`, `A cos(2πp)` |
| square | `A` if `p < 0.5`, else `-A` |
| sawtooth | `A (2p - 1)` |
| triangle | `-A` at `p = 0`, `A` at `p = 0.5` |
| pulse | `A` if `p < duty`, else 0 |

Waveforms are not band limited. Frequencies at or above Nyquist give a warning.

## Discrete signals

```cpp
signal impulse(double duration, std::size_t position = 0, const discrete_options& options = {});
signal step_signal(double duration, std::size_t start = 0, const discrete_options& options = {});
signal ramp_signal(double duration, std::size_t start = 0, const discrete_options& options = {});
```

Positions are frame indices inside the signal. `discrete_options`: `sample_rate`, `amplitude`, `channels`.

## Noise

```cpp
signal white_noises(double duration, const noise_options& options = {});
```

Uniform noise in `[-amplitude, amplitude]`, independent per channel. `noise_options`: `sample_rate`, `amplitude`, `channels`, `seed` (optional).

## Example

```cpp
namespace wave = cognitive::wave;
auto beep = wave::square_wave(880.0, 0.25, {.sample_rate = 48000, .amplitude = 0.3f});
auto noise = wave::white_noises(0.25, {.sample_rate = 48000, .amplitude = 0.05f, .seed = 42});
```
