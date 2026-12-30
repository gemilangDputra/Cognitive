# Morphology

Namespace: `cognitive::vision::morphology`. Headers: `<cognitive_vision/image_processing/morphology/morphology.hpp>`.

Operations with a square `ksize × ksize` window, mostly used on masks.

## erode

```cpp
image erode(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);
```

Window minimum; bright areas shrink.

## dilate

```cpp
image dilate(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);
```

Window maximum; bright areas grow.

## morphology_open

```cpp
image morphology_open(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);
```

Erode then dilate; removes small bright specks.

## morphology_close

```cpp
image morphology_close(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);
```

Dilate then erode; closes small dark holes.

## Example

```cpp
namespace vision = cognitive::vision;
auto img = vision::load_image("input.png", 3);
auto opened = vision::morphology::morphology_open(img, 5);
```

## Notes

- `ksize` must be odd.
- Edge pixels are replicated.
- Each has an `_inplace` form.

## See also

[Vision index](../index.md), [Image](../image.md)
