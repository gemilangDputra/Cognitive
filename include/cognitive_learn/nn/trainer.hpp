#pragma once

/**
 * @file nn/trainer.hpp
 * @brief Training loop for a model: fit, update, predict, evaluate, batch.
 *
 * The trainer does not name a concrete model, loss or optimizer. Each one is checked by a concept
 * (duck typing with exact signatures), so any type with the right shape of members works:
 *
 *   - model:     `trainable_model<M, T>`   layer_like<M, T>, and `parameters()` returns `std::vector<tensor<T>*>`
 *   - loss:      `loss_function<F, T>`     callable `f(prediction, target)` that returns `tensor<T>`
 *   - optimizer: `optimizer_like<O, T>`    `add_param(tensor<T>&)`, `step()`, `zero_grad()`
 *
 *     nn::sequential model{nn::linear<float>(2, 8), nn::relu<float>{}, nn::linear<float>(8, 2), nn::softmax<float>(0)};
 *     auto loss = [](const tensor<float>& p, const tensor<float>& t) {
 *         return loss::categorical_cross_entropy(p, t, loss::reduction::mean, 0);   // classes are rows
 *     };
 *     optimizer::sgd<float> opt(optimizer::sgd_config<float>{0.5f, 0.0f});
 *
 *     nn::trainer trainer(model, loss, opt);       // T is taken from the model
 *     std::mt19937 rng{7};
 *     trainer.fit(samples, 200, 8, rng);   // 200 epochs, batches of 8
 *     auto m = trainer.evaluate(samples, 8);       // m.loss, m.accuracy
 *     int label = trainer.predict(samples[0].input);
 *
 * Data layout: columns are samples. A sample has `input` {features, 1} and `target` {classes, 1}
 * (one-hot for classification). A mini-batch stacks them into {features, n} and {classes, n}.
 * The loss receives {classes, n} tensors, so a class-wise loss must reduce over dimension 0,
 * e.g. `categorical_cross_entropy(p, t, reduction::mean, 0)`. The default -1 is for {batch, classes}.
 *
 * The trainer registers the model's parameters with the optimizer when it is constructed, so the
 * optimizer must not already hold them.
 */

#include <cognitive/autograd/mode.hpp>
#include <cognitive/core/text.hpp>            // shape_text
#include <cognitive/log/report.hpp>           // log::raise, log::warn
#include <cognitive/properties/is_number_like.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cognitive::learn::nn {
    /// One training example: `input` {features, 1}, `target` {classes, 1}.
    template<class T>
    struct sample {
        tensor<T> input;
        tensor<T> target;
    };

    /// Several samples stacked as columns: `input` {features, n}, `target` {classes, n}.
    template<class T>
    struct mini_batch {
        tensor<T> input;
        tensor<T> target;
    };

    /// Model: a layer that also lists its trainable tensors, with `parameters()` returning exactly that type.
    template<class M, class T>
    concept trainable_model = layer_like<M, T> && requires(M& m) {
        { m.parameters() } -> std::same_as<std::vector<tensor<T>*>>;
    };

    /// Loss: callable with (prediction, target), returning a tensor of the same element type.
    template<class F, class T>
    concept loss_function = requires(const F& f, const tensor<T>& prediction, const tensor<T>& target) {
        { f(prediction, target) } -> std::same_as<tensor<T>>;
    };

    /// Optimizer: registers parameters, takes a step, and clears gradients.
    template<class O, class T>
    concept optimizer_like = requires(O& o, tensor<T>& param) {
        { o.add_param(param) } -> std::same_as<void>;
        { o.step() } -> std::same_as<void>;
        { o.zero_grad() } -> std::same_as<void>;
    };

    /**
     * @brief Training loop over a model, a loss and an optimizer.
     * @tparam T     element type (fractional).
     * @tparam Model type satisfying `trainable_model<Model, T>`.
     * @tparam Loss  type satisfying `loss_function<Loss, T>`.
     * @tparam Opt   type satisfying `optimizer_like<Opt, T>`.
     */
    template<class T, trainable_model<T> Model, loss_function<T> Loss, optimizer_like<T> Opt>
    requires properties::fractional_number<T>
    class trainer {
        public:
        /// Result of `evaluate`: mean loss over the data, and the fraction of correct labels.
        struct metrics {
            double loss = 0.0;
            double accuracy = 0.0;
        };

        /// Keeps references to `model` and `optimizer`, and copies `loss`.
        trainer(Model& model, Loss loss, Opt& optimizer)
            : model_(model), loss_(std::move(loss)), opt_(optimizer) {
            for (tensor<T>* p : model_.parameters()) opt_.add_param(*p);
        }

        /// One optimization step on one mini-batch: zero gradients, forward, loss, backward, step.
        /// Returns the loss of this batch.
        double update(const mini_batch<T>& b) {
            opt_.zero_grad();
            tensor<T> prediction = model_(b.input);
            tensor<T> loss_value = loss_(prediction, b.target);
            loss_value.backward();
            opt_.step();
            ++steps_;
            const double value = static_cast<double>(loss_value.item());
            if (!std::isfinite(value)) log::warn<log::code::loss_non_finite>("trainer::update()", steps_);
            return value;
        }

        /// Trains for `epochs` epochs, reshuffling the samples each epoch.
        /// Returns the average loss of each epoch.
        std::vector<double> fit(const std::vector<sample<T>>& data, std::size_t epochs,
                                std::size_t batch_size, std::mt19937& rng) {
            if (data.empty()) log::raise<log::code::trainer_no_samples>("trainer::fit()");
            if (batch_size == 0) log::raise<log::code::trainer_batch_size>("trainer::fit()", batch_size);

            std::vector<std::size_t> order(data.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;

            std::vector<double> epoch_losses;
            epoch_losses.reserve(epochs);
            for (std::size_t e = 0; e < epochs; ++e) {
                std::shuffle(order.begin(), order.end(), rng);
                double total = 0.0;
                for (std::size_t begin = 0; begin < order.size(); begin += batch_size) {
                    const std::size_t end = std::min(begin + batch_size, order.size());
                    const double batch_loss = update(batch(data, order, begin, end));
                    total += batch_loss * static_cast<double>(end - begin);
                }
                epoch_losses.push_back(total / static_cast<double>(data.size()));
            }
            return epoch_losses;
        }

        /// Class index with the highest output score for one input {features, 1}.
        int predict(const tensor<T>& input) {
            autograd::no_grad_guard no_grad;
            tensor<T> output = model_(input);
            return static_cast<int>(argmax_of_column(output, 0));
        }

        /// Mean loss and accuracy over `data`, computed in mini-batches without building the autograd graph.
        metrics evaluate(const std::vector<sample<T>>& data, std::size_t batch_size) {
            if (data.empty()) log::raise<log::code::trainer_no_samples>("trainer::evaluate()");
            if (batch_size == 0) log::raise<log::code::trainer_batch_size>("trainer::evaluate()", batch_size);

            std::vector<std::size_t> order(data.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;

            autograd::no_grad_guard no_grad;
            metrics m;
            std::size_t correct = 0;
            for (std::size_t begin = 0; begin < order.size(); begin += batch_size) {
                const std::size_t end = std::min(begin + batch_size, order.size());
                const mini_batch<T> b = batch(data, order, begin, end);
                tensor<T> prediction = model_(b.input);
                m.loss += static_cast<double>(loss_(prediction, b.target).item()) * static_cast<double>(end - begin);
                for (std::size_t j = 0; j < end - begin; ++j) {
                    if (argmax_of_column(prediction, j) == argmax_of_column(b.target, j)) ++correct;
                }
            }
            m.loss /= static_cast<double>(data.size());
            m.accuracy = static_cast<double>(correct) / static_cast<double>(data.size());
            return m;
        }

        /// Stacks the samples `order[begin..end)` as columns of one mini-batch.
        mini_batch<T> batch(const std::vector<sample<T>>& data, const std::vector<std::size_t>& order,
                            std::size_t begin, std::size_t end) const {
            const std::size_t n = end - begin;
            const std::size_t features = data[order[begin]].input.shape()[0];
            const std::size_t classes = data[order[begin]].target.shape()[0];

            std::vector<T> x(features * n);
            std::vector<T> y(classes * n);
            for (std::size_t j = 0; j < n; ++j) {
                const sample<T>& s = data[order[begin + j]];
                if (s.input.shape() != (shape_t{features, 1}) || s.target.shape() != (shape_t{classes, 1})) {
                    log::raise<log::code::trainer_sample_shape>(
                        "trainer::batch()", order[begin + j], shape_text(s.input.shape()),
                        shape_text(s.target.shape()), shape_text(shape_t{features, 1}),
                        shape_text(shape_t{classes, 1}));
                }
                for (std::size_t f = 0; f < features; ++f) x[f * n + j] = s.input.at({f, 0});
                for (std::size_t c = 0; c < classes; ++c) y[c * n + j] = s.target.at({c, 0});
            }
            return mini_batch<T>{tensor<T>::from_flat(shape_t{features, n}, x),
                                 tensor<T>::from_flat(shape_t{classes, n}, y)};
        }

        private:
        /// Row index of the largest value in column `col` of a {rows, cols} tensor.
        static std::size_t argmax_of_column(const tensor<T>& m, std::size_t col) {
            const std::size_t rows = m.shape()[0];
            std::size_t best = 0;
            for (std::size_t r = 1; r < rows; ++r) {
                if (m.at({r, col}) > m.at({best, col})) best = r;
            }
            return best;
        }

        Model& model_;
        Loss loss_;
        Opt& opt_;
        std::size_t steps_ = 0;
    };

    /// `trainer(model, loss, opt)` takes its element type from the model.
    template<class Model, class Loss, class Opt>
    trainer(Model&, Loss, Opt&) -> trainer<typename Model::value_type, Model, Loss, Opt>;
}
