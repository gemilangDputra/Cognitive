#include <cognitive/cognitive.hpp>
#include <cognitive_learn/activation/sigmoid.hpp>
#include <cognitive_learn/loss/mse.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <ranges>

using namespace cognitive;

namespace opt = learn::optimizer;
namespace act = learn::activation;

class neural_network {
    private:

    std::size_t num_layers_;
    std::vector<std::size_t> sizes_;
    std::vector<tensor<float>> weights_;
    std::vector<tensor<float>> biases_;

    public:

    neural_network(const std::vector<std::size_t>& sizes)
    : sizes_(sizes), num_layers_(sizes.size()) {
        // Initialize biases
        for (auto y : sizes | std::views::drop(1)) {
            biases_.push_back(
                tensor<float>::randn({y, 1})
            );
        }
    
        // Initialize weights
        for (auto [x, y] : std::views::zip(
            sizes | std::views::take(sizes.size() - 1),
            sizes | std::views::drop(1)
        )) {
            weights_.push_back(
                tensor<float>::randn({y, x})
            );
        }
    }

    tensor<float> feedforward(tensor<float> a) {
        for (auto [b,w] : std::views::zip(biases_, weights_)) {
            a = act::sigmoid(matmul(w,a)+b);
        }
        return a;
    }
};