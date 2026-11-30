#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <utility>

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

/**
 * @file logger.hpp
 * @brief The spdlog logger used by every report of the library.
 *
 * The default logger writes the bare message to stderr and shows warnings and
 * worse (`info` reports are opt-in: `log::set_level(spdlog::level::info)`).
 * Applications can silence, redirect or replace it.
 */

namespace cognitive::log {
    namespace detail_logger {
        inline std::shared_ptr<spdlog::logger> make_default() {
            auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
            auto logger = std::make_shared<spdlog::logger>("cognitive", std::move(sink));
            logger->set_pattern("%v");   // the report already says everything
            logger->set_level(spdlog::level::warn);
            return logger;
        }

        struct state {
            std::mutex mutex;
            std::shared_ptr<spdlog::logger> logger = make_default();
            std::atomic<bool> abort_on_critical{false};
        };

        inline state& get_state() {
            static state s;
            return s;
        }
    }

    /// The logger used by the library (never null).
    inline std::shared_ptr<spdlog::logger> get() {
        auto& s = detail_logger::get_state();
        std::lock_guard<std::mutex> lock(s.mutex);
        return s.logger;
    }

    /// Sends all reports to `logger` (null restores the default).
    inline void set_logger(std::shared_ptr<spdlog::logger> logger) {
        auto& s = detail_logger::get_state();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.logger = logger ? std::move(logger) : detail_logger::make_default();
    }

    /// Minimum level that is written (`spdlog::level::off` silences all).
    inline void set_level(spdlog::level::level_enum level) { get()->set_level(level); }

    /// When true a `critical` report calls `std::abort()` instead of throwing.
    inline void set_abort_on_critical(bool enable) noexcept {
        detail_logger::get_state().abort_on_critical.store(enable);
    }

    inline bool abort_on_critical() noexcept {
        return detail_logger::get_state().abort_on_critical.load();
    }
}
