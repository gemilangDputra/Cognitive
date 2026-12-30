# Tensor

Header: `<cognitive/cognitive.hpp>` (or `<cognitive/tensor/core.hpp>`).

```cpp
template<typename T, cognitive::device::kind D = cognitive::device::kind::cpu>
class tensor;
```

`tensor<T>` is a CPU tensor. `tensor<T, device::kind::opencl>` lives in device memory ([OpenCL](opencl.md)). Which operations exist depends on what `T` supports.

## Construction

Nested lists of rank 1 to 4:

```cpp
cognitive::tensor<float> v({1.f, 2.f, 3.f});
cognitive::tensor<float> m({{1.f, 2.f}, {3.f, 4.f}});
cognitive::tensor<float> w({1.f, 2.f}, cognitive::autograd::requires_grad);
```

Nested lists whose rows each hold a single element, such as `{{1.f}, {2.f}}`, are ambiguous and do not compile. Use `from_flat({2, 1}, values)` instead.

For other ranks and for filled tensors, see [Factories](factory.md). An optional `cognitive::layout` argument selects `row_major` (default) or `column_major`.

## Properties

| Member | Returns |
| --- | --- |
| `shape()`, `stride()` | `const shape_t&` |
| `size()`, `ndim()`, `offset()` | `std::size_t` |
| `layout()` | `cognitive::layout` |
| `device()` | `cognitive::device::kind` |
| `is_read_only()` | `bool` |
| `shares_storage_with(other)` | `bool` |
| `version()` | `std::uint64_t`, number of write accesses |

## Element access

| Call | Behavior |
| --- | --- |
| `t(i, j)` | Element reference (value on a const tensor); negative indices allowed |
| `t(cognitive::slice{...}, j)` | View |
| `t.at({i, j})` | Value, non-negative indices |
| `t.item()` | Value of a one-element tensor |
| `t.fill(value)` | Set every element |

```cpp
auto t = cognitive::tensor<float>::zeros({2, 3});
t(0, 1) = 5.f;
float x = t(0, 1);
```

Write `float x = t(0, 1);`, not `auto x = ...`, to get a value instead of a reference.

## Copy semantics

```cpp
auto a = cognitive::tensor<float>::zeros({2, 3});
auto b = a;          // shares storage
auto c = a.copy();   // new storage, gradients flow through it
auto d = a.detach(); // same storage, cut from the graph
```

## Comparisons and truth values

Comparisons return `tensor<bool>`. A tensor has no `operator bool`; reduce with `all()` or `any()`.

## Printing

```cpp
cognitive::print_option po{.precision = 3, .show_shape = true};
std::cout << po << t << '\n';
```

`print_option` fields: `precision` (8), `threshold` (1000), `edgeitems` (3), `linewidth` (75), `show_shape`, `show_stride`, `show_offset`, `show_layout`. Options are stored per stream.

## See also

[Factories](factory.md), [Shape](shape.md), [Memory](memory.md), [Autograd](autograd.md)
