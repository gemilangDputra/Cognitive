# Embedding

## Syntax

```cpp
template<class I, class T>
tensor<T> embedding(const tensor<I>& ids, const tensor<T>& weight,
                    std::optional<std::size_t> padding_idx = std::nullopt);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `ids` | `tensor<I>` | Whole-number ids |
| `weight` | `tensor<T>` | Table of shape `(rows, dim)` |
| `padding_idx` | `std::optional<std::size_t>` | Row that receives no gradient |

## Returns

A tensor with the shape of `ids` plus a last dimension `dim`.

## Notes

Ids outside `[0, rows)`, or non-whole values, are errors. Only `weight` is differentiable. An OpenCL overload exists.

## Example

```cpp
auto weight = cognitive::tensor<float>::randn({100, 16});
cognitive::tensor<std::int64_t> ids({{1, 2, 3}});
auto y = cognitive::learn::functional::embedding(ids, weight);   // (1, 3, 16)
```
