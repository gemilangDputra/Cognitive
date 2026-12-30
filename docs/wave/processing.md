# Signal Processing

Headers: `<cognitive_wave/processing/*.hpp>`. Each operation is a free function and a `signal` member, and returns a new signal (except `_inplace` forms).

## Amplitude

```cpp
signal normalize(const signal& input, float peak = 1.0f);
signal rescale(const signal& input, float new_min, float new_max);
```

All channels share one factor. Silent input stays silent; constant input maps to the middle of the new range. NaN or Inf samples are errors.

## Mixing

```cpp
signal mix(const signal& a, const signal& b, float gain_a = 1.0f, float gain_b = 1.0f);
```

Sample rates must match. Channel counts must match or one must be mono. The result is as long as the longer input and may exceed `[-1, 1]`.

## Length

```cpp
signal pad(const signal& input, std::size_t before, std::size_t after, float value = 0.0f);
signal crop(const signal& input, std::size_t start, std::size_t length);
```

## Time

```cpp
signal shift(const signal& input, std::ptrdiff_t offset, float fill = 0.0f);
signal reverse(const signal& input);
```

A positive offset delays. Length is unchanged.

## Windowing

```cpp
signal window(const signal& input, window_type type = window_type::hann);
tensor<float> window_values(window_type type, std::size_t length);
```

Types: `rectangular`, `hann`, `hamming`, `blackman`, `bartlett` (symmetric form).

## In-place forms

`normalize_inplace`, `rescale_inplace`, `shift_inplace`, `reverse_inplace`, `window_inplace`.

## Example

```cpp
namespace wave = cognitive::wave;
auto a = wave::sine_wave(440.0, 1.0);
auto b = wave::sine_wave(660.0, 0.5);
auto out = wave::normalize(wave::mix(a, b, 0.5f, 0.5f), 0.9f);
out = out.pad(4410, 4410).crop(0, out.frames());
```

## Not included

There is no resampling, FFT or frequency-domain filtering in this module.
