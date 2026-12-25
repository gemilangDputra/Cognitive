#include <cognitive/cognitive.hpp>
#include <iostream>

using namespace cognitive;

int main() {
    auto x = tensor<double>::full({2}, 3.0);
    x.set_requires_grad(true);
    
    auto q = x * 2.0;
    q *= 3.0;                              // warning W0309
    q.sum().backward();
    
    std::cout << q << '\n';                // [18, 18], nilainya benar
    std::cout << *x.grad() << '\n';        // [2, 2], gradiennya salah
}