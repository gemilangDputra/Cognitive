#pragma once

#include <concepts>
#include <utility>

/**
 * @file mode.hpp
 * @brief Grad mode: whether operations record the graph (per thread).
 *
 * @code
 *   {
 *       autograd::no_grad_guard guard;      // nothing below is recorded
 *       auto y = model(x);                  // y does not require grad
 *   }                                       // previous mode restored here
 * @endcode
 */

namespace cognitive::autograd {
    namespace detail_mode {
        inline bool& enabled() noexcept {
            thread_local bool flag = true;
            return flag;
        }
    }

    inline bool is_grad_enabled() noexcept { return detail_mode::enabled(); }
    inline void set_grad_enabled(bool on) noexcept { detail_mode::enabled() = on; }

    /// Sets the grad mode for a scope and restores the previous one.
    class grad_mode_guard {
    public:
        explicit grad_mode_guard(bool on) noexcept : previous_(is_grad_enabled()) {
            set_grad_enabled(on);
        }
        grad_mode_guard(const grad_mode_guard&) = delete;
        grad_mode_guard& operator=(const grad_mode_guard&) = delete;
        ~grad_mode_guard() { set_grad_enabled(previous_); }

    private:
        bool previous_;
    };

    /// Operations in this scope are not recorded (inference, parameter updates).
    class no_grad_guard : public grad_mode_guard {
    public:
        no_grad_guard() noexcept : grad_mode_guard(false) {}
    };

    /// Turns recording back on inside a `no_grad_guard` scope.
    class enable_grad_guard : public grad_mode_guard {
    public:
        enable_grad_guard() noexcept : grad_mode_guard(true) {}
    };

    /// Runs `fn()` with recording off.
    template<std::invocable Fn>
    decltype(auto) no_grad(Fn&& fn) {
        const no_grad_guard guard;
        return std::forward<Fn>(fn)();
    }
}
