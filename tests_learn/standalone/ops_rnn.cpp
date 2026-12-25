// Standalone check: `<cognitive_learn/functional/rnn_layer.hpp>` is the only cognitive header included here, and it must be
// enough to build tensors and run a recurrent layer with its gradient (the program has to link).
#include <cognitive_learn/functional/rnn_layer.hpp>

int main() {
    using cognitive::tensor;
    tensor<float> x = tensor<float>::ones({3, 2, 4});
    tensor<float> h = tensor<float>::zeros({2, 5});
    tensor<float> wi = tensor<float>::ones({20, 4});
    tensor<float> wh = tensor<float>::ones({20, 5});
    wi.set_requires_grad(true);
    auto r = cognitive::rnn_layer(cognitive::rnn_cell::lstm, x, h, &h, wi, wh);
    r.output.backward(tensor<float>::ones(r.output.shape()));
    return 0;
}
