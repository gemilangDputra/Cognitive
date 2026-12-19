#include <cognitive/autograd/mode.hpp>
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>
#include "blob.hpp"

using namespace cognitive;
using namespace cognitive::learn;

int main() {
    auto train = make_blobs(200, 0.6f, 1);
    auto test  = make_blobs(50, 0.6f, 2);

    // 1. Model: urutan layer. T diambil dari layer pertama.
    nn::sequential model{
        nn::linear<float>(2, 16),
        nn::relu<float>{},
        nn::linear<float>(16, 5),
        nn::softmax<float>(0)
    };

    // 2. Loss: kelas ada di baris (dimensi 0), jadi reduksi di dimensi 0.
    auto loss = [](const tensor<float>& p, const tensor<float>& t) {
        return loss::categorical_cross_entropy(p, t, loss::reduction::mean, 0);
    };

    // 3. Optimizer: learning rate 0.1, momentum 0.9.
    optimizer::sgd<float> opt(
    optimizer::sgd_config<float>{
        .learning_rate=0.1f, 
        .momentum=0.9f
    });

    // 4. Trainer: mendaftarkan parameter model ke optimizer saat dibuat.
    nn::trainer trainer(model, loss, opt);

    std::mt19937 rng{7};
    auto epoch_losses = trainer.fit(train, 30, 16, rng);   // 30 epoch, batch 16
    std::cout << "loss awal=" << epoch_losses.front() << " akhir=" << epoch_losses.back() << "\n";

    auto m = trainer.evaluate(test, 16);
    std::cout << "test loss=" << m.loss << " akurasi=" << m.accuracy << "\n";

    int label = trainer.predict(test[0].input);   // input {2, 1}
    std::cout << "prediksi sample 0 = " << label << "\n";

    const std::vector<float> points{-4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    std::printf("%8s %6s   %s\n", "x", "kelas", "probabilitas [k0 k1 k2 k3 k4]");
    for (float v : points) {
        // Input 2 fitur: x = v, y = 0 (sesuai linear(2, 16)).
        tensor<float> x = tensor<float>::from_flat(shape_t{2, 1}, std::vector<float>{v, 0.0f});
        const int cls = trainer.predict(x);

        tensor<float> p = [&] {
            autograd::no_grad_guard no_grad;
            return model(x);
        }();

        std::printf("%8.2f %6d   [", v, cls);
        for (std::size_t k = 0; k < 5; ++k) std::printf("%s%.3f", k ? " " : "", p.at({k, 0}));
        std::printf("]\n");
    }
}