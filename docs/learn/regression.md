# Regression

Namespace: `cognitive::learn::regression`. Headers: `<cognitive_learn/regression/NAME.hpp>`.

All models are `template<class T, device::kind D = cpu>` with:

```cpp
void fit(const tensor<T, D>& x, const tensor<T, D>& y);   // x (samples, features), y (samples) or (samples, 1)
tensor<T, D> predict(const tensor<T, D>& x) const;
bool fitted() const;
```

## Linear models

They also provide `coef()` and `intercept()`.

| Class | Method | Options (defaults) |
|---|---|---|
| `linear_regressor` | Closed form or gradient descent | `solver` (`closed_form`), `fit_intercept` (true), `learning_rate` (0.01), `epochs` (1) |
| `ridge_regressor` | L2 penalty | `alpha` (1), `fit_intercept` |
| `lasso_regressor` | L1, coordinate descent | `alpha` (1), `fit_intercept`, `max_iter` (1000), `tol` (1e-4) |
| `elastic_net_regressor` | L1 and L2 | lasso options plus `l1_ratio` (0.5) |

`linear_regressor::loss_history()` returns values only for gradient descent. Lasso and elastic net provide `iterations()`.

## Neighbors and support vectors

| Class | Options (defaults) |
|---|---|
| `knn_regressor` | `n_neighbors` (5), `weights` (`knn_weights::uniform` or `distance`), `n_jobs` (0 = all threads) |
| `svr_regressor` | `kernel` (`rbf`, `linear`, `polynomial`), `C` (1), `epsilon` (0.1), `gamma` (0 = automatic), `degree` (3), `coef0` (0), `tol` (1e-3), `max_iter` |

## Trees and ensembles

| Class | Options (defaults) |
|---|---|
| `decision_tree_regressor` | `max_depth` (0 = unlimited), `min_samples_split` (2), `min_samples_leaf` (1), `max_features` (0 = all), `seed` (42), `splitter` |
| `random_forest_regressor` | `n_trees` (100), `bootstrap` (true), `seed`, `tree`, `n_jobs` |
| `extra_trees_regressor` | Same; `bootstrap` false, random splits |
| `gradient_boosting_regressor` | `n_estimators` (100), `learning_rate` (0.1), `max_depth` (3), `subsample` (1.0) and tree limits |

## Example

```cpp
#include <cognitive_learn/regression/ridge_regressor.hpp>
using namespace cognitive;

std::vector<double> values{1., 2., 3.};
auto x = tensor<double>::from_flat({3, 1}, values);
tensor<double> y({2., 4., 6.});
learn::regression::ridge_regressor<double> model({.alpha = 0.1});
model.fit(x, y);
auto pred = model.predict(tensor<double>::full({1, 1}, 4.0));
```

## Notes

- Lasso, elastic net, KNN, SVR and tree models compute on the host and copy device tensors.
- Scale features before KNN and SVR.
