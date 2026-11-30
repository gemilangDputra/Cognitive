#pragma once

namespace cognitive::autograd {
    /// Tag type: pass `autograd::requires_grad` to a tensor constructor or
    /// factory to make the new tensor a gradient-tracking leaf.
    struct requires_grad_t {};

    inline constexpr requires_grad_t requires_grad{};
}
