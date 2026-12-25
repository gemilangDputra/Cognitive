# Autograd

Reverse-mode automatic differentiation for `cognitive::tensor`: design, principles and limits. The code is in `include/cognitive/autograd/`.

- [Philosophy](#philosophy)
- [Using it](#using-it)
- [The graph](#the-graph)
- [The backward pass](#the-backward-pass)
- [Saved tensors and versions](#saved-tensors-and-versions)
- [In-place operations](#in-place-operations)
- [Grad mode](#grad-mode)
- [Adding an operation](#adding-an-operation)
- [Limits](#limits)

## Philosophy

Cognitive puts value safety first, then data safety, then performance. For autograd this means:

- **A wrong gradient is worse than an error.** When a value needed by the backward pass has changed, `backward()` stops.
- **Define by run.** The graph is whatever your C++ code executed. Loops and `if` need no special syntax.
- **Pay only when asked.** Nothing is recorded unless an input requires a gradient.
- **The type decides.** Any element type that behaves like a real number (`properties::fractional_number`) can carry gradients, not only `float` and `double`.
- **Operations own their derivatives.** Each operation records its own backward function. The engine only orders and runs them.

## Using it

```cpp
#include <cognitive/cognitive.hpp>
#include <iostream>

int main() {
    using cognitive::tensor;

    auto x = tensor<double>::full({2}, 3.0);
    x.set_requires_grad(true);              // x is now a leaf

    auto y = (x * x).sum();
    y.backward();
    std::cout << *x.grad() << '\n';         // tensor([6., 6.])
}
```

| Call | Meaning |
| --- | --- |
| `set_requires_grad(bool)`, or `autograd::requires_grad` in a factory | Make a leaf that collects a gradient |
| `backward()` | Start from a single-element tensor |
| `backward(g)` | Start from any shape, with `g` of the same shape as the initial gradient |
| `grad()` | `std::optional`: a read-only view of the gradient, empty if there is none |
| `zero_grad()` | Drop the collected gradient |
| `detach()` | Same storage, cut from the graph |

Gradients **accumulate**: two calls to `backward()` add up until `zero_grad()`.

## The graph

A tensor holds a pointer to the node that produced it. A node holds pointers to the nodes of its inputs. The graph therefore points backwards, from results to leaves.

```text
x (AccumulateGrad) <── Mul <── Sum  <── y
                  <──┘
```

| Node | Made by | Holds |
| --- | --- | --- |
| `accumulate_node` | a leaf | the accumulated gradient, protected by a mutex |
| `function_node` | an operation | a name, the backward function, the saved tensor versions |

An input that needs no gradient has a null edge. Views (`transpose`, `slice`, `reshape`, ...) are operations too: they get their own node, so gradients flow back through them.

Nodes are shared and reference counted. A part of the graph lives as long as a tensor can still reach it. Destruction uses an explicit stack, not recursion, so a long chain cannot overflow the call stack.

## The backward pass

`backward()` runs in three steps:

1. **Count.** For every reachable node, count how many consumers must deliver a gradient.
2. **Run.** A node runs when all of them have delivered. A value used several times receives the sum.
3. **Release.** Backward functions and saved tensors are freed.

Because of step 3, a second `backward()` on the same graph is error `E0504`. Use `backward(true)` (retain the graph) to run it again.

## Saved tensors and versions

The backward of `a * b` reads the values of `a` and `b`. The backward of `a + b` reads neither. Each operation lists only what it reads.

Every storage has a version that grows each time write access is requested. The node remembers the version, and `backward()` compares it:

```cpp
auto m = x * 2.0;
auto p = m * m;      // the backward of Mul reads m
m += 1.0;            // m changes
p.sum().backward();  // error E0506
```

The version belongs to the whole storage. Writing to another slice of the same storage is also reported. That is a deliberate choice: a false alarm is cheaper than a wrong gradient.

## In-place operations

`+= -= *= /=` are recorded, so `auto q = x * 2.0; q *= 3.0;` gives the gradient 6. The write happens in place; the old values are copied only when the backward needs them (`*=` and `/=` with an operand that requires grad, or an operand sharing the storage).

Every node remembers the version of its own result. A handle made before the write (for example a view) is stale, and using it in a recorded operation or `backward()` is error `E0506`. Any write counts, including `t(i) = v`, `request_write()` and writes under `no_grad_guard`.

With grad mode on, these throw `E0309` and write nothing:

- a leaf that requires grad, or a view of one
- a broadcast view that repeats elements
- a tensor without grad that shares its storage with another handle
- `fill`, `maximum_`, `minimum_`, `pow_` and the unary `name_()` functions on a tensor that requires grad

Use the out-of-place form, or `no_grad_guard` for parameter updates.

## Grad mode

Recording is on by default and is a **per thread** setting.

| Tool | Effect |
| --- | --- |
| `no_grad_guard` | Off for a scope |
| `enable_grad_guard` | On again inside such a scope |
| `no_grad(fn)` | Run one function with recording off |

Use `no_grad_guard` for inference and parameter updates. The backward pass itself also runs with recording off.

## Adding an operation

Compute the result, then record it when a gradient is needed:

```cpp
#include <cognitive/cognitive.hpp>
#include <array>

namespace autograd = cognitive::autograd;

cognitive::tensor<double> twice(const cognitive::tensor<double>& x) {
    auto out = x.detach() * 2.0;                       // the values, not recorded
    if (autograd::needs_graph(x)) {
        autograd::record(out, "Twice", std::array{&x},
            [](const cognitive::tensor<double>& g) {
                autograd::grad_list<double> result(1);  // one entry per input
                result[0] = g * 2.0;
                return result;
            });
    }
    return out;
}
```

If the backward reads the values of a tensor, pass it in the `saved` list, for example `{&x}`, so that its version is checked. If an input was broadcast, reduce its gradient back to the input shape.

## Limits

- **Not every in-place operation can be recorded.** See [In-place operations](#in-place-operations).
- **No higher-order gradients.** The backward pass is not recorded.
- **One backward per graph at a time.** Do not run `backward()` on the same graph from several threads.
- **Integers have no gradients.** Asking for one is an error.

See also [Memory](memory.md).
