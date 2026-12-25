#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>
#include <cognitive_learn/functional/unfold_plan.hpp>
#include <cognitive_learn/kernel/native/unfold_native.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file unfold.hpp
 * @brief Implementation behind cognitive_learn/functional/unfold.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {

        /// Records `out = move_blocks(x)`; its backward is the opposite move.
        template<class T>
        void record_blocks(tensor<T>& out, const tensor<T>& x, std::vector<std::ptrdiff_t> map, std::size_t batch,
                           std::size_t volume, bool gather) {
            if constexpr (autograd::differentiable<T>) {
                if (autograd::needs_graph(x)) {
                    autograd::record(out, gather ? "Unfold" : "Fold", std::array<const tensor<T>*, 1>{&x},
                        [shape = x.shape(), map = std::move(map), batch, volume, gather](const tensor<T>& g) {
                            autograd::grad_list<T> r;
                            r.emplace_back(move_blocks(g, shape, map, batch, volume, !gather));
                            return r;
                        });
                }
            }
        }
    }
}
