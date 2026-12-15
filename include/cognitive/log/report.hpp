#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <spdlog/fmt/fmt.h>

#include <cognitive/log/codes.hpp>
#include <cognitive/log/logger.hpp>

/**
 * @file report.hpp
 * @brief `raise` / `warn` / `info`: how the library reports a catalog entry.
 *
 *     log::raise<log::code::dim_out_of_range>("transpose()", dim, ndim, lo, hi);
 *
 * produces (and logs, and throws as `std::out_of_range`):
 *
 *     Cognitive Error in transpose() due to dimension 5 is out of range for a
 *     tensor with 2 dimension(s) (valid range: [-2, 1]) [E0101]
 *
 * The code selects the severity, the exception type and the text, so a call
 * site only names *what* happened and gives the values. A `critical` report
 * throws `critical_error` (or aborts, see `set_abort_on_critical`).
 */

namespace cognitive {
    inline constexpr std::string_view library_name = "Cognitive";

    /// Thrown for `critical` reports: an invariant of the library is broken.
    class critical_error : public std::runtime_error {
        using std::runtime_error::runtime_error;
    };
}

namespace cognitive::log {
    /// `Cognitive <Level> in <where> due to <reason> [<code>]`.
    inline std::string compose(const entry& e, std::string_view where, std::string_view reason) {
        return fmt::format("{} {} in {} due to {} [{}{:04}]", library_name, to_string(e.level),
                           where, reason, letter(e.level), static_cast<unsigned>(e.id));
    }

    namespace detail_report {
        template<code C, class... Args>
        std::string render(std::string_view where, Args&&... args) {
            constexpr const entry& e = find(C);
            // Compile-time check: placeholders match the arguments given.
            constexpr std::string_view text = e.text;
            fmt::format_string<Args...> pattern{text};
            return compose(e, where, fmt::format(pattern, std::forward<Args>(args)...));
        }

        template<fail_kind K>
        [[noreturn]] void throw_kind(const std::string& message) {
            if constexpr (K == fail_kind::invalid_argument) throw std::invalid_argument(message);
            else if constexpr (K == fail_kind::out_of_range) throw std::out_of_range(message);
            else if constexpr (K == fail_kind::length_error) throw std::length_error(message);
            else if constexpr (K == fail_kind::logic_error) throw std::logic_error(message);
            else if constexpr (K == fail_kind::overflow_error) throw std::overflow_error(message);
            else if constexpr (K == fail_kind::domain_error) throw std::domain_error(message);
            else throw std::runtime_error(message);
        }
    }

    /// Reports an `error` or `critical` entry: logs it, then throws.
    template<code C, class... Args>
    [[noreturn]] void raise(std::string_view where, Args&&... args) {
        constexpr const entry& e = find(C);
        static_assert(e.level == severity::error || e.level == severity::critical,
                      "raise<>() is for error and critical codes; use warn<>() or info<>()");
        const std::string message = detail_report::render<C>(where, std::forward<Args>(args)...);

        if constexpr (e.level == severity::critical) {
            get()->log(spdlog::level::critical, "{}", message);
            if (abort_on_critical()) std::abort();
            throw critical_error(message);
        } else {
            get()->log(spdlog::level::err, "{}", message);
            detail_report::throw_kind<e.kind>(message);
        }
    }

    /// Reports a `warning` entry (risky, but the operation goes ahead).
    template<code C, class... Args>
    void warn(std::string_view where, Args&&... args) {
        static_assert(find(C).level == severity::warning, "warn<>() needs a warning code");
        const auto logger = get();
        if (logger->should_log(spdlog::level::warn)) {
            logger->log(spdlog::level::warn, "{}",
                        detail_report::render<C>(where, std::forward<Args>(args)...));
        }
    }

    /// Reports an `info` entry.
    template<code C, class... Args>
    void info(std::string_view where, Args&&... args) {
        static_assert(find(C).level == severity::info, "info<>() needs an info code");
        const auto logger = get();
        if (logger->should_log(spdlog::level::info)) {
            logger->log(spdlog::level::info, "{}",
                        detail_report::render<C>(where, std::forward<Args>(args)...));
        }
    }
}
