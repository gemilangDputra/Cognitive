# Cognitive Documentation

The project overview is in the [main README](../README.md).

## Get started

- [Get Started](GET_STARTED.md): your first model, using wave and learn.
- By module: [core](cognitive/get-started.md), [learn](cognitive_learn/get-started.md), [vision](cognitive_vision/get-started.md), [wave](cognitive_wave/get-started.md).

## Build and install

- [Install](INSTALL.md): install the library and use it with `find_package(cognitive)`.
- [Build scripts](BUILD.md): `build.sh` and `build.bat`, with all their options.
- [CMake](CMAKE.md): layout of `cmake/`, dependencies, and how to add a backend or a module.

## Modules

- [Cognitive Core](cognitive.md): tensors, backends, linear algebra, save and load.
  - [Autograd](cognitive/autograd.md) and [Memory](cognitive/memory.md): design and principles.
  - [Errors](cognitive/errors.md), [Backends](cognitive/backends.md) and [Threading](cognitive/threading.md).
- [Cognitive Learn](cognitive_learn.md): layers, losses, optimisers, the trainer and text.
- [Cognitive Vision](cognitive_vision.md): images and video.
- [Cognitive Wave](cognitive_wave.md): signals, generators and audio files.
