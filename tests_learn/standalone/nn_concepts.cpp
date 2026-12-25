// Standalone check: `<cognitive_learn/nn/concepts.hpp>` is the only cognitive header included here, and it must be
// enough to use the concepts on user types (the program has to link).
#include <cognitive_learn/nn/concepts.hpp>

#include <vector>

using cognitive::tensor;
namespace nn = cognitive::learn::nn;

struct model {
    tensor<float> forward(const tensor<float>& x) { return x; }
    void collect_parameters(std::vector<tensor<float>*>&) {}
    std::vector<tensor<float>*> parameters() { return {}; }
};
struct loss {
    tensor<float> operator()(const tensor<float>& p, const tensor<float>&) const { return p; }
};
struct optimizer {
    void add_param(tensor<float>&) {}
    void step() {}
    void zero_grad() {}
};

static_assert(nn::trainable_model<model, float>);
static_assert(nn::loss_function<loss, float>);
static_assert(nn::optimizer_like<optimizer, float>);
static_assert(!nn::trainable_model<loss, float>);
static_assert(!nn::loss_function<optimizer, float>);
static_assert(!nn::optimizer_like<model, float>);

int main() { return 0; }
