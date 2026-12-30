# Cognitive Documentation

Cognitive is a modular C++20 library (version 1.5.0) for numerical computing, machine learning, computer vision and audio signals. All modules share one data type, `cognitive::tensor`.

## Modules

| Module | Namespace | CMake target | Responsibility |
| --- | --- | --- | --- |
| [Cognitive (core)](cognitive/index.md) | `cognitive` | `cognitive::cognitive` | Tensors, autograd, linear algebra, devices, I/O |
| [Learn](learn/index.md) | `cognitive::learn` | `cognitive::learn` | Neural networks, losses, optimizers, classic models, tokenization |
| [Vision](vision/index.md) | `cognitive::vision` | `cognitive::vision` | Images, image processing, video |
| [Wave](wave/index.md) | `cognitive::wave` | `cognitive::wave` | Audio signals and audio files |

The core is always built. The other modules are enabled with CMake options.

## Start here

1. [Install](INSTALL.md)
2. [Build options](BUILD.md)
3. [Get started](get-Started.md)
