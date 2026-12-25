# Cognitive

**Cognitive** is a modular **C++20** library for building programs that work with
numbers, images and sound, and that can learn from that data.

It started as a tensor engine and has grown into a set of modules that share one
data type, `cognitive::tensor`. You can load an image or an audio signal, process
it, and train a neural network on it, all in C++ and in one build.

- **One foundation.** Tensors, automatic differentiation and linear algebra.
- **Domain modules.** Neural networks, computer vision, and audio and signals.
- **Pay for what you use.** The core is always built; each module is switched on
  with a CMake option.
- **Native first.** Built-in kernels by default, with BLAS, oneDNN, Eigen and
  LAPACK as optional accelerators.
  
## Modules

| Module | What it does |
| --- | --- |
| [Core](docs/cognitive.md) | Tensors, autograd, linear algebra, save and load |
| [Learn](docs/cognitive_learn.md) | Neural network layers, losses, optimizers and a trainer |
| [Vision](docs/cognitive_vision.md) | Images, image processing and video |
| [Wave](docs/cognitive_wave.md) | Signals and audio files |

Planned: **Lab** (scientific computing), **Geo** (geometry) and **Playground** (notebook-style environment).

## Get Started

You need a C++20 compiler, CMake 3.18 or newer and spdlog.

[Get Started](docs/GET_STARTED.md) takes you to a first trained model.

## Documentation

- [Documentation index](docs/README.md)
- [Install](docs/INSTALL.md)
- [Build options and dependencies](docs/BUILD.md)
- [CMake layout and plug-ins](docs/CMAKE.md)
- [Changelog](CHANGELOG.md)

## License

See [LICENSE](LICENSE).
