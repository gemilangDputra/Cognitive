# Trainer

Header: `<cognitive_learn/nn/trainer.hpp>`.

## Syntax

```cpp
trainer(Model& model, Loss loss, Opt& optimizer, batch_layout layout = batch_layout::columns);
```

The model and optimizer are kept by reference. The trainer registers the model's parameters, so the optimizer must not already hold them. All three must be on the same device.

## Members

| Member | Returns |
|---|---|
| `fit(samples, epochs, batch_size, std::mt19937& rng)` | `std::vector<double>`, average loss per epoch |
| `update(mini_batch)` | `double`, loss of one step |
| `predict(input)` | `int`, class with the highest score |
| `evaluate(samples, batch_size)` | `metrics{loss, accuracy}` |
| `batch(samples, order, begin, end)` | `mini_batch` |
| `layout()` | `batch_layout` |

The trainer switches training and evaluation mode itself.

## Example

```cpp
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <iostream>

int main() {
    using cognitive::tensor;
    namespace nn = cognitive::learn::nn;
    namespace loss = cognitive::learn::loss;
    namespace optim = cognitive::learn::optimizer;

    auto column = [](float first, float second) {
        std::vector<float> values{first, second};
        return tensor<float>::from_flat({2, 1}, values);
    };
    std::vector<nn::sample<float>> data{
        {column(0.f, 1.f), column(1.f, 0.f)},
        {column(1.f, 0.f), column(0.f, 1.f)}};

    nn::sequential model{nn::linear<float>(2, 8), nn::relu<float>{}, nn::linear<float>(8, 2)};
    auto criterion = [](const tensor<float>& p, const tensor<float>& t) {
        return loss::categorical_cross_entropy_with_logits(p, t, loss::reduction::mean, 0);
    };
    optim::sgd_config<float> config;
    config.learning_rate = 0.5f;
    optim::sgd<float> opt(config);

    nn::trainer trainer(model, criterion, opt);
    std::mt19937 rng{7};
    trainer.fit(data, 100, 2, rng);
    std::cout << trainer.predict(data[0].input) << '\n';
}
```

## Notes

- In `columns` layout, classes are dimension 0, so class-wise losses need `dim = 0`.
- Layers and trainer must be given the same [layout](../data.md); this is not checked.
- `accuracy` is a classification measure.
