# RNN, LSTM and GRU

## Syntax

```cpp
rnn(x, weights, opt);          rnn(x, h0, weights, opt);
lstm(x, weights, opt);         lstm(x, h0, c0, weights, opt);
gru(x, weights, opt);          gru(x, h0, weights, opt);
```

`weights` is a `std::vector<rnn_weights<T>>`, ordered layer 0, layer 0 reversed (if bidirectional), layer 1, and so on.

| `rnn_weights` | Shape |
|---|---|
| `weight_ih` | `(gates * hidden, input)` |
| `weight_hh` | `(gates * hidden, hidden)` |
| `bias_ih`, `bias_hh` | `(gates * hidden)`, optional |

Gates: 1 for RNN, 4 for LSTM (i, f, g, o), 3 for GRU (r, z, n).

## Options (`rnn_options`)

`bidirectional` (false), `batch_first` (true), `dropout` (0.0), `training` (true), `nonlinearity` (`tanh` or `relu`, RNN only).

## Returns

`rnn_result{output, hidden}`; `lstm_result{output, hidden, cell}`. Omitted initial states are zero.

A single-layer, single-direction `rnn_layer` function also exists in `functional/rnn_layer.hpp`.

## Example

```cpp
namespace F = cognitive::learn::functional;
using T = cognitive::tensor<float>;
std::vector<F::rnn_weights<float>> w{{T::randn({32, 8}), T::randn({32, 8})}};   // LSTM, hidden 8
auto result = F::lstm(T::randn({2, 5, 8}), w);   // output (2, 5, 8)
```
