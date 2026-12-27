#pragma once

/**
 * @file nn/trainer.hpp
 * @brief Training loop for a model: fit, update, predict, evaluate, batch.
 *
 * The trainer does not name a concrete model, loss or optimizer. Each one is checked by a concept
 * (duck typing with exact signatures, public in nn/concepts.hpp), so any type with the right shape of members works:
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
 * Data layout, set by the last constructor argument (`nn::batch_layout`, see data/layout.hpp):
 *
 *   columns (default)  A sample has `input` {features, 1} and `target` {classes, 1} (one-hot for
 *                      classification). A mini-batch stacks them into {features, n} and {classes, n}.
 *                      The loss receives {classes, n} tensors, so a class-wise loss must reduce over
 *                      dimension 0, e.g. `categorical_cross_entropy(p, t, reduction::mean, 0)`.
 *   batch_first        A sample has `input` {features...} (any rank, no batch dimension, e.g. {C, H, W})
 *                      and `target` {classes}. A mini-batch stacks them along a new dimension 0 into
 *                      {n, features...} and {n, classes}. The loss receives {n, classes} tensors, so the
 *                      default dimension -1 of `categorical_cross_entropy` is the right one. This is the
 *                      layout of the convolution layers:
 *
 *     nn::sequential model{nn::conv2d<float>(1, 4, 3), nn::relu<float>{}, nn::flatten<float>{},
 *                          nn::linear<float>(4 * 6 * 6, 2, nn::batch_layout::batch_first), nn::softmax<float>(-1)};
 *     nn::trainer trainer(model, loss, opt, nn::batch_layout::batch_first);
 *
 * The model must be built for the same layout as the trainer; this is not checked.
 *
 * Device: the trainer works where the model is. `sample`s are host tensors; each mini-batch is copied to the
 * model's device. The optimizer must be for the same device, and the loss must accept its tensors:
 *
 *     constexpr auto gpu = cognitive::device::kind::opencl;
 *     nn::sequential model{nn::linear<float, gpu>(2, 8), nn::relu<float, gpu>{}, nn::linear<float, gpu>(8, 2)};
 *     optimizer::sgd<float, gpu> opt(optimizer::sgd_config<float>{0.1f});
 *
 * The trainer registers the model's parameters with the optimizer when it is constructed, so the
 * optimizer must not already hold them.
 */

#include <cognitive/autograd/mode.hpp>
#include <cognitive/log/report.hpp>           // log::raise, log::warn
#include <cognitive/properties/is_number_like.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/data/data.hpp>       // sample, mini_batch, make_batch, batch_layout
#include <cognitive_learn/nn/layout.hpp>      // nn::batch_layout
#include <cognitive_learn/nn/concepts.hpp>    // trainable_model, loss_function, optimizer_like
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
    // Data types live in cognitive_learn/data/; these names keep `nn::sample` and `nn::mini_batch` working.
    using data::sample;
    using data::mini_batch;

    /**
     * @brief Training loop over a model, a loss and an optimizer.
     * @tparam T     element type (fractional).
     * @tparam Model type satisfying `trainable_model<Model, T>`.
     * @tparam Loss  type satisfying `loss_function<Loss, T>`.
     * @tparam Opt   type satisfying `optimizer_like<Opt, T>`.
     */
    template<class T, class Model, class Loss, class Opt>
    requires properties::fractional_number<T> && trainable_model<Model, T, device_of_v<Model>>
             && loss_function<Loss, T, device_of_v<Model>> && optimizer_like<Opt, T, device_of_v<Model>>
    class trainer {
        public:
        /// The model's device. Samples stay on the host; each batch is moved there.
        static constexpr device::kind device_kind = device_of_v<Model>;
        using tensor_type = tensor<T, device_kind>;

        /// Result of `evaluate`: mean loss over the data, and the fraction of correct labels.
        struct metrics {
            double loss = 0.0;
            double accuracy = 0.0;
        };

        /// Keeps references to `model` and `optimizer`, and copies `loss`.
        /// `layout` says how samples are stacked into a batch; the model must expect the same one.
        trainer(Model& model, Loss loss, Opt& optimizer, batch_layout layout = batch_layout::columns)
            : model_(model), loss_(std::move(loss)), opt_(optimizer), layout_(layout) {
            for (tensor_type* p : model_.parameters()) opt_.add_param(*p);
        }

        /// One optimization step on one mini-batch: zero gradients, forward, loss, backward, step.
        /// Returns the loss of this batch.
        double update(const mini_batch<T, device_kind>& b) {
            set_training(model_, true);
            opt_.zero_grad();
            tensor_type prediction = model_(b.input);
            tensor_type loss_value = loss_(prediction, b.target);
            loss_value.backward();
            opt_.step();
            ++steps_;
            const double value = static_cast<double>(loss_value.item());
            if (!std::isfinite(value)) log::warn<log::code::loss_non_finite>("trainer::update()", steps_);
            return value;
        }

        /// The same for a batch on the host, when the model is on another device.
        double update(const mini_batch<T>& b) requires (device_kind != device::kind::cpu) {
            return update(data::to_device<device_kind>(b));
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

        /// Class index with the highest output score for one input:
        /// {features, 1} for `columns`, {features...} (no batch dimension) for `batch_first`.
        int predict(const tensor_type& input) {
            autograd::no_grad_guard no_grad;
            const training_scope<Model> evaluation(model_, false);
            // `batch_first` needs a batch of one: {1, features...}
            const tensor_type output = layout_ == batch_layout::columns ? model_(input) : model_(input.unsqueeze(0));
            return static_cast<int>(argmax_of_sample(on_host(output), 0));
        }

        /// The same for an input on the host, when the model is on another device.
        int predict(const tensor<T>& input) requires (device_kind != device::kind::cpu) {
            return predict(input.template to<device_kind>());
        }

        /// Mean loss and accuracy over `data`, computed in mini-batches without building the autograd graph.
        metrics evaluate(const std::vector<sample<T>>& data, std::size_t batch_size) {
            if (data.empty()) log::raise<log::code::trainer_no_samples>("trainer::evaluate()");
            if (batch_size == 0) log::raise<log::code::trainer_batch_size>("trainer::evaluate()", batch_size);

            std::vector<std::size_t> order(data.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;

            autograd::no_grad_guard no_grad;
            const training_scope<Model> evaluation(model_, false);
            metrics m;
            std::size_t correct = 0;
            for (std::size_t begin = 0; begin < order.size(); begin += batch_size) {
                const std::size_t end = std::min(begin + batch_size, order.size());
                const mini_batch<T> host = data::make_batch(data, order, begin, end, layout_, "trainer::evaluate()");
                const mini_batch<T, device_kind> b = data::to_device<device_kind>(host);
                const tensor_type prediction = model_(b.input);
                m.loss += static_cast<double>(loss_(prediction, b.target).item()) * static_cast<double>(end - begin);
                const tensor<T> scores = on_host(prediction);    // read back once per batch
                for (std::size_t j = 0; j < end - begin; ++j) {
                    if (argmax_of_sample(scores, j) == argmax_of_sample(host.target, j)) ++correct;
                }
            }
            m.loss /= static_cast<double>(data.size());
            m.accuracy = static_cast<double>(correct) / static_cast<double>(data.size());
            return m;
        }

        /// Stacks the samples `order[begin..end)` into one mini-batch on the model's device, as columns or along
        /// a new first dimension, depending on the layout.
        mini_batch<T, device_kind> batch(const std::vector<sample<T>>& data, const std::vector<std::size_t>& order,
                                         std::size_t begin, std::size_t end) const {
            return data::to_device<device_kind>(data::make_batch(data, order, begin, end, layout_, "trainer::batch()"));
        }

        /// The layout this trainer stacks batches in.
        batch_layout layout() const noexcept { return layout_; }

        private:
        static tensor<T> on_host(const tensor_type& t) {
            if constexpr (device_kind == device::kind::cpu) return t;
            else return t.to_host();
        }

        /// Index of the largest class score of sample `j` of a 2-d tensor: down column `j` of {classes, n}
        /// for `columns`, along row `j` of {n, classes} for `batch_first`.
        std::size_t argmax_of_sample(const tensor<T>& m, std::size_t j) const {
            const bool by_column = layout_ == batch_layout::columns;
            const std::size_t classes = by_column ? m.shape()[0] : m.shape()[1];
            const auto score = [&](std::size_t c) { return by_column ? m.at({c, j}) : m.at({j, c}); };
            std::size_t best = 0;
            for (std::size_t c = 1; c < classes; ++c) {
                if (score(c) > score(best)) best = c;
            }
            return best;
        }

        Model& model_;
        Loss loss_;
        Opt& opt_;
        batch_layout layout_;
        std::size_t steps_ = 0;
    };

    /// `trainer(model, loss, opt)` takes its element type from the model.
    template<class Model, class Loss, class Opt>
    trainer(Model&, Loss, Opt&) -> trainer<typename Model::value_type, Model, Loss, Opt>;

    template<class Model, class Loss, class Opt>
    trainer(Model&, Loss, Opt&, batch_layout) -> trainer<typename Model::value_type, Model, Loss, Opt>;
}
