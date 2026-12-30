# Loss Functions

Namespace: `cognitive::learn::loss`. Headers: `<cognitive_learn/loss/NAME.hpp>`.

## Reduction

```cpp
enum class reduction { mean, sum, none };
```

`mean` averages all loss values, `sum` adds them, and `none` keeps them. With `none`, `backward()` needs an initial gradient or a further reduction.

## Losses

- [Mean squared error](mse.md)
- [Mean absolute error](mae.md)
- [Huber](huber.md)
- [Log-cosh](log-cosh.md)
- [Binary cross-entropy](binary-cross-entropy.md)
- [Categorical cross-entropy](categorical-cross-entropy.md)
- [Sparse categorical cross-entropy](sparse-categorical-cross-entropy.md)
- [Negative log-likelihood](nll.md)
- [KL divergence](kl-divergence.md)
- [Focal](focal.md)
- [Hinge](hinge.md)
- [Contrastive](contrastive.md)
- [Cosine embedding](cosine-embedding.md)
