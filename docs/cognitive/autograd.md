# Automatic Differentiation

Reverse-mode autograd. Nothing is recorded unless an input requires a gradient.

## API

| Call | Meaning |
|---|---|
| `autograd::requires_grad` | Factory or constructor tag that makes a leaf |
| `set_requires_grad(bool)` | Start or stop tracking a leaf |
| `requires_grad()`, `is_leaf()`, `grad_fn_name()` | Inspection |
| `backward(retain_graph = false)` | From a one-element tensor |
| `backward(grad, retain_graph = false)` | With an initial gradient of the same shape |
| `grad()` | `std::optional<tensor>`, read-only |
| `zero_grad()` | Clear the accumulated gradient |
| `detach()` | Cut from the graph |

## Grad mode

```cpp
{
    cognitive::autograd::no_grad_guard guard;   // nothing recorded here
}
cognitive::autograd::no_grad([&] { /* ... */ });
```

`enable_grad_guard` turns recording back on. Grad mode is per thread.

## Example

```cpp
using namespace cognitive;
auto x = tensor<double>::full({2}, 3.0);
x.set_requires_grad(true);

auto y = (x * x).sum();
y.backward();
std::cout << *x.grad() << '\n';   // tensor([6., 6.])
```

## Behavior and limits

- Gradients accumulate until `zero_grad()`.
- The graph is freed by `backward()`; pass `true` to run it again.
- If a tensor needed by the backward pass was modified, `backward()` fails instead of returning a wrong gradient. The check covers the whole storage.
- In-place writes on leaves that require grad are refused while grad mode is on. Update parameters under `no_grad_guard`.
- No higher-order gradients. Integer tensors have no gradients.
- Do not call `backward()` on one graph from several threads.
- A gradient does not cross devices.

## See also

[Tensor](tensor.md), [Memory](memory.md)
