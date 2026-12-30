# Optimizers

Namespace: `cognitive::learn::optimizer`.

- [SGD](sgd.md)
- [Adam / AdamW](adam.md)
- [RMSprop](rmsprop.md)

## Shared members

| Member | Effect |
|---|---|
| `add_param(param)` | Register a tensor |
| `step()`, `zero_grad()` | Update; clear gradients |
| `set_grad_clip_norm(max_norm)` | Clip by global L2 norm inside `step()` |
| `set_grad_clip_value(limit)` | Clip each element to `[-limit, limit]` |
| `clear_grad_clip()` | Disable clipping |
| `config()` | Hyperparameters |
| `save(file or stream)`, `load(...)` | Optimizer state in `.copt` form |

A `.copt` file stores hyperparameters and state, **not the parameters**. Load it into an optimizer whose parameters were added in the same order. `optimizer::inspect_copt(file)` reads only the header. Clipping settings are not saved.

Custom optimizers can be used with the trainer if they provide `add_param`, `step` and `zero_grad`.
