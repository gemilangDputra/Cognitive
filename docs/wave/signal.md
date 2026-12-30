# Signal

Header: `<cognitive_wave/signal/signal.hpp>`.

`wave::signal` stores a `tensor<float>` of shape `(frames, channels)`; mono is `(frames, 1)`. A frame is one sample per channel. Values are nominally in `[-1, 1]`. A signal is never empty. Copying shares samples; `clone()` copies them.

## Construction

```cpp
explicit signal(std::size_t frames, std::size_t channels = 1, std::size_t sample_rate = 44100);
static signal from_tensor(const tensor<float>& samples, std::size_t sample_rate);
static signal from_samples(std::span<const float> samples, std::size_t sample_rate, std::size_t channels = 1);
```

`from_tensor` shares samples and detaches them from autograd. `from_samples` copies interleaved data.

## Members

| Member | Result |
|---|---|
| `sample_rate()`, `frames()`, `channels()`, `size()` | Sizes |
| `duration()` | Seconds |
| `data()` | `(frames, channels)` tensor |
| `channel(i)` | `(frames)` view |
| `at(frame, channel = 0)` | One sample |
| `to_vector()` | Interleaved copy |
| `peak()` | Largest absolute sample |
| `metadata()` | `signal_metadata{title, artist, album, comment, date}` |

Processing operations are also members. See [Processing](processing.md). They record no gradients.
