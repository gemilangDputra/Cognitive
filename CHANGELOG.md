# Changelog

## [Unreleased]

### Added (install)
- The library can be installed (`cmake --install`) and used with `find_package(cognitive)`. New option `COGNITIVE_INSTALL`, new `--install` / `--prefix` in `build.sh` and `build.bat`, and `docs/INSTALL.md`.

### Fixed
- In-place operations no longer give silently wrong gradients. `auto q = x * 2.0; q *= 3.0;` used to report the gradient of `x * 2.0`.
- `+= -= *= /=` on a result are now recorded by autograd.

### Changed (breaking)
- Using a result after its storage was written through another handle, or under `no_grad_guard`, is error `E0506`.
- In-place operations that autograd cannot record throw `std::logic_error` (`E0309`, was the warning `W0309`). See `docs/cognitive/autograd.md`.

### Added
- A unary functor may bring its own kernels (`onednn()`, `eigen()`, `name`), so a module can accelerate an operation the core does not know.
- `backend::eltwise` also accepts a `dnnl::algorithm`.
- `activation::sigmoid_(x)`, the in-place sigmoid.
- `cognitive_learn/nn/concepts.hpp`: `trainable_model`, `loss_function` and `optimizer_like` as public concepts, usable without the trainer. Their names and namespace are unchanged.

### Unchanged
- `activation::tanh` stays as before: tanh is a core math function.
- The log catalog stays in the core (`cognitive/log/codes.hpp`), including the codes used by `cognitive_learn`.

### Verification
- Built and passed: `learn_activation`, `learn_sequence`, `nn_layers`, `mathx` (Eigen, BLAS, LAPACK and oneDNN enabled).
- Not run after this change: the other tests, the header and standalone checks, a build without accelerators, vision, wave, examples and playground.
