# Shape, Geometry and Views

A tensor's geometry is its shape, stride and offset. Most shape operations return a **view**: no data is copied, and writes are visible through every view.

## Views

| Member | Effect |
| --- | --- |
| `view()`, `as_const()` | Same elements; `as_const()` is read-only |
| `transpose(dim0, dim1)` | Swap two dimensions |
| `permute({dims...})` | Reorder dimensions |
| `slice(dim, cognitive::slice{start, stop, step})` | NumPy-style slice, clamped |
| `slice(dim, begin, end)` | Strict `[begin, end)` |
| `select(dim, index)` | Take one index; the dimension disappears |
| `unsqueeze(dim)`, `squeeze()`, `squeeze(dim)` | Add or remove size-1 dimensions |
| `diagonal(k = 0)` | Diagonal of a 2-D tensor |
| `expand(shape)`, `broadcast_to(shape)` | Broadcast with stride 0 |
| `reshape({dims...})` | New shape; one `-1` allowed |
| `flatten(start_dim = 0, end_dim = -1)` | Merge dimensions |

`reshape` fails when the strides do not allow a view; use `copy().reshape(...)`.

Most have free forms (`cognitive::transpose(t, 0, 1)`). There is no free `slice`, because `cognitive::slice` is the range struct.

Forms ending in `_` (`transpose_`, `permute_`, `slice_`, `select_`, `reshape_`, `flatten_`, `squeeze_`, `unsqueeze_`, `expand_`, `diagonal_`) change the handle itself.

## Joining

```cpp
tensor cat(const tensor& other, std::ptrdiff_t dim = 0) const;
tensor stack(const tensor& other, std::ptrdiff_t dim = 0) const;
// free forms
cognitive::cat({a, b}, dim);
cognitive::stack({a, b}, dim);
```

`cat` joins along an existing dimension; other dimensions must match. `stack` adds a new dimension; shapes must be equal. Both copy and support autograd.

## Broadcasting

Element-wise operations and comparisons broadcast their operands. In-place operations never enlarge the target.

## Example

```cpp
auto t = cognitive::tensor<float>::arange(12.f).reshape({3, 4});
auto row = t.select(0, 1);                                        // shape (4)
auto cols = t.slice(1, cognitive::slice{0, cognitive::slice_end, 2});  // shape (3, 2)
auto tr = t.transpose(0, 1);                                      // shape (4, 3)
```
