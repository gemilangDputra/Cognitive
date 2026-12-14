#pragma once

/**
 * @file optimizer/is_optimizer.hpp
 * @brief Concepts that tell whether a type is an optimizer config, or an optimizer built on `optimizer_base`.
 *
 * `is_optimizer_config<C>`: a config is plain data. It must be default-constructible and have
 *   fractional `learning_rate` and `momentum` members. Checked by structure, not by inheritance,
 *   so `sgd_config<float>{0.1f, 0.0f}` stays a simple aggregate.
 *
 * `is_optimizer<O>`: an optimizer must
 *   - derive publicly from `optimizer_base<O, T, Config>` (CRTP), where T and Config are its own
 *     `value_type` and `config_type`,
 *   - have a fractional `value_type` and a config that satisfies `is_optimizer_config`,
 *   - provide `step()`. The other shared members (`add_param`, `zero_grad`) come from the base.
 *
 * Modules such as `nn` constrain their template parameters with these concepts and never name `sgd`.
 */

#include <concepts>

#include <cognitive/properties/is_number_like.hpp>   // properties::fractional_number
#include <cognitive_learn/optimizer/optimizer_base.hpp>

namespace cognitive::learn::optimizer {
    /// Config check: default-constructible, with a fractional `learning_rate`. Other fields are optional.
    template<class C>
    concept is_optimizer_config = std::default_initializable<C> && requires(const C& c) {
        { c.learning_rate } -> properties::fractional_number;
    };

    /// Optimizer check: derives from `optimizer_base`, has `step()`, and its types are well formed.
    template<class O>
    concept is_optimizer =
        requires {
            typename O::value_type;
            typename O::config_type;
        }
        && properties::fractional_number<typename O::value_type>
        && is_optimizer_config<typename O::config_type>
        && std::derived_from<O, optimizer_base<O, typename O::value_type, typename O::config_type>>
        && requires(O& o) {
            { o.step() } -> std::same_as<void>;
        };
}