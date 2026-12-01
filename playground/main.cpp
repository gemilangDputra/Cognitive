#include <iostream>
#include <cognitive/cognitive.hpp>

int main() {
    cognitive::tensor<float> x =
    cognitive::tensor<float>::arange(1,26).reshape({5,5});
    cognitive::tensor<float> y =
    cognitive::tensor<float>::arange(0,25).reshape({5,5});
    
    cognitive::tensor<float> w = cognitive::tensor<float>::randn(
        {5,5}, cognitive::autograd::requires_grad
    );
    cognitive::tensor<float> b = cognitive::tensor<float>::randn(
        {5,5}, cognitive::autograd::requires_grad
    );

    auto z = x.matmul<cognitive::backend::onednn>(w) + b;
    auto loss = cognitive::mean((z-y)*(z-y));

    loss.backward();

    std::cout << *w.grad() << "\n";
    std::cout << *b.grad() << "\n";
}
