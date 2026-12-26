#pragma once

/**
 * @file device/opencl/runtime.hpp
 * @brief Process-wide OpenCL state: the default context and the kernels already created.
 */

#include <cognitive/device/opencl/task.hpp>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>

namespace cognitive::device::opencl {
    /// The context of tensors made without one, created on first use.
    /// Never released: OpenCL drivers may already be unloaded when static objects are destroyed.
    inline const std::shared_ptr<context>& default_context() {
        static const auto* const instance = new std::shared_ptr<context>(context::create());
        return *instance;
    }

    /// One `task` per context, file, kernel and build options. Thread safe.
    /// The reference stays valid while the caller holds `ctx`.
    inline task& cached_task(const std::shared_ptr<context>& ctx, const std::string& file,
                             const std::string& kernel, const std::string& options) {
        using key = std::tuple<context*, std::string, std::string, std::string>;
        static std::mutex mutex;
        static auto* const tasks = new std::map<key, std::unique_ptr<task>>();

        const std::lock_guard<std::mutex> lock(mutex);
        const key wanted{ctx.get(), file, kernel, options};
        if (const auto hit = tasks->find(wanted); hit != tasks->end()) return *hit->second;

        auto made = std::make_unique<task>(ctx, file, kernel, options);

        // A task keeps its context alive: drop those of contexts that only this cache still holds.
        std::map<context*, long> cached;
        for (const auto& entry : *tasks) ++cached[std::get<0>(entry.first)];
        std::erase_if(*tasks, [&](const auto& entry) {
            return entry.second->owner().use_count() == cached[std::get<0>(entry.first)];
        });

        return *tasks->emplace(wanted, std::move(made)).first->second;
    }
}
