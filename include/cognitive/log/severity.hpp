#pragma once

#include <string_view>

namespace cognitive::log {
    /**
     * @brief How serious a report is.
     *
     *  - `info`     : something worth knowing, nothing is wrong.
     *  - `warning`  : the operation goes ahead, but it is risky.
     *  - `error`    : the call is wrong (bad shape, bad index, ...); it throws.
     *  - `critical` : an invariant of the library itself is broken; fatal.
     */
    enum class severity { info, warning, error, critical };

    constexpr std::string_view to_string(severity level) noexcept {
        switch (level) {
            case severity::info:     return "Info";
            case severity::warning:  return "Warning";
            case severity::error:    return "Error";
            case severity::critical: return "Critical";
        }
        return "Error";
    }

    /// One letter used in report codes: I0701, W0308, E0103, C0306.
    constexpr char letter(severity level) noexcept {
        switch (level) {
            case severity::info:     return 'I';
            case severity::warning:  return 'W';
            case severity::error:    return 'E';
            case severity::critical: return 'C';
        }
        return 'E';
    }
}
