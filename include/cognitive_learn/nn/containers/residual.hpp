#pragma once

/**
 * @file nn/containers/residual.hpp
 * @brief Residual (skip) connection around a chain of layers: `y = shortcut(x) + body(x)`.
 *
 *     nn::residual block{nn::linear<float>(16, 16), nn::relu<float>{}, nn::linear<float>(16, 16)};
 *     auto y = block(x);                   // x + body(x)
 *
 *     // when the body changes the shape, give the shortcut a layer of its own
 *     nn::residual down{nn::shortcut{nn::linear<float>(16, 32)},
 *                       nn::linear<float>(16, 32), nn::relu<float>{}, nn::linear<float>(32, 32)};
 *
 *     nn::sequential model{nn::linear<float>(8, 16), block, nn::relu<float>{}};   // containers nest
 *
 * The body runs like `nn::sequential`. Both branches must give the same shape (no broadcasting). `train()` /
 * `eval()` reach the body and the shortcut. Parameters: the body's, then the shortcut's. As with `sequential`,
 * do not move or copy the block after registering its parameters with an optimizer.
 */

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/module.hpp>

namespace cognitive::learn::nn {
    /// Marks the layer of a projected shortcut in the argument list of `residual`.
    template<class L>
    struct shortcut {
        L layer;
    };
    template<class L>
    shortcut(L) -> shortcut<L>;

    /// The default shortcut: `x` itself.
    struct identity_shortcut {};

    template<class T, class Shortcut, class... Layers>
    class residual : public module<residual<T, Shortcut, Layers...>, T, detail::first_device_v<Layers...>> {
        using base = module<residual<T, Shortcut, Layers...>, T, detail::first_device_v<Layers...>>;
        static constexpr device::kind D = detail::first_device_v<Layers...>;
        static constexpr bool projected = !std::is_same_v<Shortcut, identity_shortcut>;

        public:
        using value_type = T;

        explicit residual(Layers... layers) requires (!projected) : body_(std::move(layers)...) {}

        residual(shortcut<Shortcut> projection, Layers... layers) requires projected
            : body_(std::move(layers)...), shortcut_(std::move(projection.layer)) {
            static_assert(layer_like<Shortcut, T, D>, "the shortcut must be a layer of the same element type and device");
        }

        tensor<T, D> forward(const tensor<T, D>& x) {
            const tensor<T, D> y = body_.forward(x);
            tensor<T, D> skip = x;
            if constexpr (projected) skip = shortcut_.forward(x);
            if (y.shape() != skip.shape()) {
                log::raise<log::code::residual_shape>("residual::forward()", shape_text(y.shape()), shape_text(skip.shape()));
            }
            return skip + y;
        }

        void collect_parameters(std::vector<tensor<T, D>*>& out) {
            body_.collect_parameters(out);
            if constexpr (projected) shortcut_.collect_parameters(out);
        }

        void train(bool mode = true) {
            base::train(mode);
            body_.train(mode);
            if constexpr (projected) set_training(shortcut_, mode);
        }

        /// Layer of the body at position `I`.
        template<std::size_t I>
        auto& layer() { return body_.template layer<I>(); }

        private:
        sequential<T, Layers...> body_;
        [[no_unique_address]] Shortcut shortcut_{};
    };

    template<class First, class... Rest>
    residual(First, Rest...) -> residual<typename First::value_type, identity_shortcut, First, Rest...>;

    template<class S, class... Layers>
    residual(shortcut<S>, Layers...) -> residual<typename S::value_type, S, Layers...>;
}
