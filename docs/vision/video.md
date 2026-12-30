# Video

Namespace: `cognitive::vision::video`. Headers: `<cognitive_vision/video/*.hpp>`. Uses FFmpeg.

## Whole videos

```cpp
std::vector<video_frame> load_video(const std::string& path, const load_options& options = {});
void save_video(std::span<const video_frame> frames, const std::string& path, const video_options& options = {});
void save_video(std::span<const image> pictures, const std::string& path, const video_options& options = {});
video_frame read_video_frame(const std::string& path, std::int64_t index);
video_options read_video_options(const std::string& path);
```

`load_options`: `first` (0), `count` (-1, to the end), `step` (1).

## Streaming

| `video_reader(path)` | |
|---|---|
| `read()` | `std::optional<video_frame>`, empty at the end |
| `skip()` | Drop a frame |
| `width()`, `height()`, `fps()`, `duration_seconds()`, `frame_count()`, `frames_read()` | Properties; counts may be estimates |
| `encode_options()` | Options matching the source |

| `video_writer(path, options)` | |
|---|---|
| `write(frame or image)` | Encode one frame |
| `close()` | Finish; call it to learn about errors |
| `frames_written()`, `width()`, `height()` | State |

## video_frame

8-bit packed pixels: `gray8`, `rgb24`, `rgba32`. Members include `data()`, `index()`, `timestamp_seconds()`, `is_key_frame()`, `to_image()` and static `from_image(img)`.

## video_options

Main fields: `codec`, `container`, `fps` (30), `crf`, `qscale`, `bitrate`, `preset`, `tune`, `profile`, `pix_fmt`, `gop`, `max_b_frames`, `threads`, `width`, `height`, `codec_options`, `container_options`.

## Example

```cpp
namespace video = cognitive::vision::video;
video::video_reader in("in.mp4");
video::video_writer out("out.mp4", in.encode_options());
while (auto frame = in.read()) {
    out.write(frame->to_image());
}
out.close();
```

## Limitations

- Output has no audio.
- Frames are timed by order and `fps`; frame time stamps are ignored.
- Codec availability depends on your FFmpeg build. `yuv420p` needs even dimensions.
