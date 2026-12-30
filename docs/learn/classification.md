# Classification

Namespace: `cognitive::learn::classification`. Headers: `<cognitive_learn/classification/NAME.hpp>`.

Labels are class indices `0, 1, 2, ...` stored as `T`; the class count is the largest label plus one.

```cpp
void fit(const tensor<T, D>& x, const tensor<T, D>& y);
tensor<T, D> predict(const tensor<T, D>& x) const;        // (samples)
tensor<T, D> predict_proba(const tensor<T, D>& x) const;  // (samples, classes), not on svc_classifier
bool fitted() const;
std::size_t class_count() const;
```

## Models

| Class | Options (defaults) |
|---|---|
| `logistic_regression` | `C` (1), `fit_intercept`, `max_iter` (100), `tol` (1e-4) |
| `knn_classifier` | `n_neighbors` (5), `weights`, `n_jobs` |
| `gaussian_nb_classifier` | `var_smoothing` (1e-9) |
| `svc_classifier` | `kernel` (`rbf`), `C` (1), `gamma` (0 = automatic), `degree` (3), `coef0`, `tol` (1e-3), `max_iter` |
| `decision_tree_classifier` | `criterion` (`gini` or `entropy`), `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `seed`, `splitter` |
| `random_forest_classifier` | `n_trees` (100), `bootstrap` (true), `seed`, `tree`, `n_jobs` |
| `extra_trees_classifier` | Same; `bootstrap` false, random splits |
| `gradient_boosting_classifier` | `n_estimators` (100), `learning_rate` (0.1), `max_depth` (3), `subsample` (1.0) and tree limits |

`logistic_regression` also has `coef()`, `intercept()` and `iterations()`. `svc_classifier` has `decision_function()` and `support_count()`; with more than two classes it trains one-vs-rest.

## Example

```cpp
#include <cognitive_learn/classification/logistic_regression.hpp>
using namespace cognitive;

std::vector<double> values{0., 1., 3., 4.};
auto x = tensor<double>::from_flat({4, 1}, values);
tensor<double> y({0., 0., 1., 1.});
learn::classification::logistic_regression<double> model({.C = 1.0});
model.fit(x, y);
auto labels = model.predict(x);
auto proba = model.predict_proba(x);
```

## Notes

Fitting uses host memory for logistic regression, SVC, gradient boosting and trees; device tensors are copied. There is no model save or load API for these classes.
