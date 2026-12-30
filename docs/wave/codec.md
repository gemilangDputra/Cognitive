# Audio Codec

Headers: `<cognitive_wave/codec/*.hpp>`. Uses libsndfile.

## Whole files

```cpp
signal load_audio(const std::string& path);
void save_audio(const signal& input, const std::string& path, const encoder_options& options = {});
```

## Block by block

```cpp
audio_decoder(const std::string& path);
const audio_info& info() const noexcept;
const signal_metadata& metadata() const noexcept;
std::optional<signal> read(std::size_t max_frames);
signal read_all();

audio_encoder(const std::string& path, std::size_t sample_rate, std::size_t channels,
              const encoder_options& options = {}, const signal_metadata& metadata = {});
void write(const signal& block);
void close();
```

## Options

| `encoder_options` | Values |
|---|---|
| `format` | `automatic` (by extension), `wav`, `flac`, `ogg`, `opus`, `mp3`, `aiff`, `au`, `caf` |
| `samples` | `automatic`, `pcm_16`, `pcm_24`, `pcm_32`, `float32`, `float64` |
| `quality` | 0–1, lossy formats only |

`automatic` samples means 16-bit PCM for lossless formats. Lossy formats require `automatic`.

`audio_info`: `sample_rate`, `channels`, `frames`, `format`, `encoding`.

## Example

```cpp
namespace wave = cognitive::wave;
wave::audio_decoder in("input.flac");
wave::audio_encoder out("output.wav", in.info().sample_rate, in.info().channels);
while (auto block = in.read(4096)) out.write(*block);
out.close();
```

## Notes

- Integer input is scaled to `[-1, 1]`; samples outside that range are clipped on integer or lossy output.
- Format support and metadata round-trips depend on the libsndfile build and format.
