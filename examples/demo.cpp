// Walk-through of the API: construction, views, reshape, indexing, arithmetic,
// matmul, autograd (backward, no_grad), print_option and the error archive.
// Build with CMake (see README) and run `demo`.
#include <iostream>

#include <cognitive/cognitive.hpp>

int main() {
    using cognitive::tensor;
    using cognitive::print_option;
    using cognitive::slice;
    namespace autograd = cognitive::autograd;

    // --- construction (numpy style) ---------------------------------------
    tensor<double> a({{1, 2, 3}, {4, 5, 6}});           // np.array
    auto zeros = tensor<float>::zeros({2, 3});          // np.zeros
    auto weights = tensor<float>::ones({2, 2}, autograd::requires_grad);

    std::cout << a << "\n\n" << zeros << "\n\n" << weights << "\n\n";

    // --- views are tensors that share storage -------------------------------
    auto transposed = a.transpose(0, 1);                // no data copied
    auto column = a(slice{}, 1);                        // all rows, column 1
    column.fill(0.5);                                   // visible through `a`
    std::cout << "a after writing through a view:\n" << a << "\n\n";

    a(-1, -1) = 60;                                     // negative index
    auto snapshot = a.copy();                           // deep copy
    const auto& read_only = a;
    std::cout << "const view is read-only: " << read_only.view().is_read_only() << "\n\n";

    // --- reshape / flatten: views only, they never copy ------------------------
    std::cout << "reshape (3, 2):\n" << a.reshape({3, -1}) << "\n"
              << "flatten: " << a.flatten() << "\n\n";

    // --- arithmetic, broadcasting, matmul ------------------------------------
    tensor<double> row({10, 20, 30});
    std::cout << "a + row (broadcast):\n" << a + row << "\n\n";
    std::cout << "a.matmul(a^T):\n" << a.matmul(a.transpose(0, 1)) << "\n\n";
    std::cout << "arange / linspace:\n" << tensor<int>::arange(5) << "\n"
              << tensor<double>::linspace(0, 1, 5) << "\n\n";

    // --- autograd ---------------------------------------------------------------
    tensor<double> w({{0.5, -1.0}, {2.0, 0.25}}, autograd::requires_grad);
    tensor<double> x({{1.0, 2.0}, {3.0, 4.0}});
    auto loss = (x.matmul(w) * 2.0).sum();              // records the graph
    loss.backward();                                    // d loss / d w
    std::cout << "loss: " << loss << "\ngrad of w:\n" << *w.grad() << "\n\n";
    {
        autograd::no_grad_guard guard;                  // inference: nothing is recorded
        std::cout << "under no_grad requires_grad = " << (w * 2.0).requires_grad() << "\n\n";
    }

    // --- print options: set them on the stream with <<, like std::setw ------
    print_option po{.precision = 3,
                    .show_shape = true,
                    .show_stride = true,
                    .show_offset = true,
                    .show_layout = true};
    std::cout << po;
    std::cout << "transposed view with all metadata:\n" << transposed << "\n\n";

    std::cout << print_option{};                        // back to the defaults
    std::cout << "defaults again:\n" << transposed << "\n\n";

    // --- v0.5: eye / diag, element-wise math, free functions, backends ---------
    namespace be = cognitive::backend;
    tensor<float> m({{-1.5f, 2.f}, {0.5f, -4.f}});
    std::cout << "eye(3, 4, 1):\n" << tensor<float>::eye(3, 4, 1) << "\n"
              << "diag({1, 2}, -1):\n" << tensor<float>::diag({1.f, 2.f}, -1) << "\n"
              << "relu (maximum with 0):\n" << cognitive::maximum(m, 0.f) << "\n"
              << "clamp(-1, 1):\n" << m.clamp(-1.f, 1.f) << "\n"
              << "min / max (free functions): " << cognitive::min(m) << " " << cognitive::max(m) << "\n";
    auto t = m;
    t.transpose_(0, 1).abs_();                          // in-place view + in-place math
    std::cout << "transpose_().abs_():\n" << t << "\n"
              << "matmul on a named backend:\n" << cognitive::matmul<be::native>(m, m) << "\n"
              << "last backend used: " << be::to_string(be::last_used()) << "\n\n";

    // --- build configuration -------------------------------------------------
    std::cout << "cognitive " << cognitive::version_string << "\n"
              << "BLAS: " << cognitive::config::has_blas
              << ", LAPACK: " << cognitive::config::has_lapack
              << ", Eigen: " << cognitive::config::has_eigen
              << ", oneDNN: " << cognitive::config::has_onednn << "\n";
}
