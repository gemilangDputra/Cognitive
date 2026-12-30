# Containers

## sequential

Header: `<cognitive_learn/nn/containers/sequential.hpp>`. Runs layers in order and collects their parameters.

```cpp
namespace nn = cognitive::learn::nn;
nn::sequential model{
    nn::linear<float>(4, 8),
    nn::relu<float>{},            // use {} for layers without arguments
    nn::linear<float>(8, 2)};

auto y = model(cognitive::tensor<float>::randn({4, 3}));   // (2, 3)
```

All layers must use the same element type.

## residual

Header: `<cognitive_learn/nn/containers/residual.hpp>`. Computes `shortcut(x) + body(x)`.

```cpp
nn::residual block{nn::linear<float>(16, 16), nn::relu<float>{}, nn::linear<float>(16, 16)};
nn::residual down{nn::shortcut{nn::linear<float>(16, 32)},
                  nn::linear<float>(16, 32), nn::relu<float>{}};
```

Both branches must produce the same shape.

## Important

Containers store layers by value and `parameters()` returns pointers into them. Do not move or copy a container after registering its parameters with an optimizer.

`train()` and `eval()` propagate to every layer. Containers can be nested.
