#pragma once

/**
 * @file optimizer/is_optimizer.hpp
 * @brief Concepts that tell whether a type is an optimizer config, or an optimizer.
 *
 * `is_optimizer_config<C>`: a config is plain data. It must be default-constructible and have
 *   fractional `learning_rate` and `momentum` members. Checked by structure, not by inheritance,
 *   so `sgd_config<float>{0.1f, 0.0f}` stays a simple aggregate.
 *
 * `is_optimizer<O>`: an optimizer is whatever behaves like one, whether or not it derives from
 *   `optimizer_base`:
 *   - a fractional `value_type` and a `config_type` that satisfies `is_optimizer_config`,
 *   - `add_param(tensor<value_type, D>&)`, `step()` and `zero_grad()`, with `D` = `O::device_kind` (CPU if absent).
 *   The shared members come from `optimizer_base<O, T, Config, D>` (CRTP) for the built-in optimizers; a type
 *   that provides the same members by itself is accepted too. `built_on_optimizer_base<O>` is the stricter
 *   question "does it derive from `optimizer_base`?" for code that needs the base's save and load.
 *
 * Modules such as `nn` constrain their template parameters with these concepts and never name `sgd`.
 */

#include <concepts>

#include <cognitive/properties/is_number_like.hpp>   // properties::fractional_number
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/optimizer/optimizer_base.hpp>

namespace cognitive::learn::optimizer {
    /// Config check: default-constructible, with a fractional `learning_rate`. Other fields are optional.
    template<class C>
    concept is_optimizer_config = std::default_initializable<C> && requires(const C& c) {
        { c.learning_rate } -> properties::fractional_number;
    };

    /// The device of the parameters an optimizer takes: `O::device_kind`, or the CPU when it has none.
    template<class O>
    inline constexpr device::kind optimizer_device = device::kind::cpu;

    template<class O> requires requires { O::device_kind; }
    inline constexpr device::kind optimizer_device<O> = O::device_kind;

    /// Optimizer check, by behaviour: well-formed types, and `add_param`, `step` and `zero_grad`.
    template<class O>
    concept is_optimizer =
        requires {
            typename O::value_type;
            typename O::config_type;
        }
        && properties::fractional_number<typename O::value_type>
        && is_optimizer_config<typename O::config_type>
        && requires(O& o, tensor<typename O::value_type, optimizer_device<O>>& param) {
            { o.add_param(param) } -> std::same_as<void>;
            { o.step() } -> std::same_as<void>;
            { o.zero_grad() } -> std::same_as<void>;
        };

    /// An optimizer that derives from `optimizer_base` (and so has its `save` and `load`).
    template<class O>
    concept built_on_optimizer_base =
        is_optimizer<O> &&
        std::derived_from<O, optimizer_base<O, typename O::value_type, typename O::config_type, optimizer_device<O>>>;
}
