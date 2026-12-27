#pragma once

/**
 * @file kernel/opencl/unfold.hpp
 * @brief `unfold` / `fold` on the device. The index map is built on the CPU and uploaded once per call.
 */

#include <cognitive_learn/kernel/opencl/opencl.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cognitive::learn::functional::detail {
    /// The device form of `move_blocks` (kernel/native/unfold_native.hpp).
    template<class T>
    tensor<T, device::kind::opencl> move_blocks(const tensor<T, device::kind::opencl>& from, const shape_t& to_shape,
                                                const std::vector<std::ptrdiff_t>& map, std::size_t batch,
                                                std::size_t volume, bool gather) {
        using G = tensor<T, device::kind::opencl>;
        using L = tensor<std::conditional_t<std::is_void_v<T>, T, std::int64_t>, device::kind::opencl>;
        using cognitive::learn::cl_ops::kernel;
        const G source = from.packed();
        G to = G::empty_on(source.context(), to_shape);
        if (to.size() == 0) return to;
        if (source.size() == 0 || map.empty()) { to.fill(T{}); return to; }

        const auto upload = [&](const std::vector<std::int64_t>& v) {
            return L::from_flat_on(source.context(), shape_t{v.size()}, v);
        };
        if (gather) {
            const L index = upload(std::vector<std::int64_t>(map.begin(), map.end()));
            kernel<T>(to.context(), "unfold.cl", "unfold_gather").run(to.size(), source.cl_buffer(), index.cl_buffer(),
                to.cl_buffer(), static_cast<cl_ulong>(map.size()), static_cast<cl_ulong>(volume));
        } else {
            // The columns that add into each image element, grouped by element.
            std::vector<std::int64_t> start(volume + 1, 0);
            for (const std::ptrdiff_t at : map) if (at >= 0) ++start[static_cast<std::size_t>(at) + 1];
            for (std::size_t e = 0; e < volume; ++e) start[e + 1] += start[e];
            std::vector<std::int64_t> list(static_cast<std::size_t>(start[volume]) + 1, 0), next = start;
            for (std::size_t i = 0; i < map.size(); ++i) {
                if (map[i] >= 0) list[static_cast<std::size_t>(next[static_cast<std::size_t>(map[i])]++)] = static_cast<std::int64_t>(i);
            }
            const L first = upload(start), columns = upload(list);
            kernel<T>(to.context(), "unfold.cl", "fold_sum").run(to.size(), source.cl_buffer(), first.cl_buffer(),
                columns.cl_buffer(), to.cl_buffer(), static_cast<cl_ulong>(volume), static_cast<cl_ulong>(map.size()));
        }
        (void)batch;
        return to;
    }
}
#endif
