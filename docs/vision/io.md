# Image Input and Output

Header: `<cognitive_vision/image/io.hpp>`.

## Syntax

```cpp
image load_image(const std::string& path, std::size_t channels = 0);
void save_image(const image& img, const std::string& path, int jpeg_quality = 90);
```

## Parameters

| Parameter | Description |
|---|---|
| `channels` | 0 keeps the file's count (gray+alpha becomes RGBA); 1, 3 or 4 converts |
| `jpeg_quality` | 1–100, JPEG only |

Save formats follow the extension: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tga`. Images need 1, 3 or 4 channels. Read failures throw `std::runtime_error`.

## Example

```cpp
auto img = cognitive::vision::load_image("photo.jpg", 3);
cognitive::vision::save_image(img, "photo.png");
```
