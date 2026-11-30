#pragma once

#include <cstddef>
#include <ios>
#include <ostream>

/**
 * @file print_options.hpp
 * @brief Per-stream print settings: `print_option po(...); std::cout << po;`
 *
 * The options are stored *inside the stream* (via `std::ios_base::pword`),
 * so different streams never interfere. Nothing global is mutated, and in
 * particular the stream's own formatting (`std::setprecision`, `std::fixed`,
 * ...) is neither read nor changed by a `print_option`.
 *
 * When a tensor is printed, its `print_option` always wins: the precision of
 * the elements comes from `print_option::precision` and `std::setprecision`
 * has no effect on tensors (it still applies to every other value printed
 * on the same stream). A stream with no `print_option` uses the defaults
 * below. As with any stream, do not change options of one stream from
 * several threads at once.
 *
 * @code
 *   cognitive::print_option po(3);               // precision 3
 *   std::cout << po;
 *   std::cout << t;                              // uses po
 *
 *   std::cout << cognitive::print_option{.precision = 3, .show_shape = true};
 *   std::cout << cognitive::print_option{};      // back to the defaults
 * @endcode
 *
 * `print_options` is kept as an alias of `print_option`.
 */

namespace cognitive {
    /// numpy-like print settings plus tensor metadata switches.
    struct print_option {
        /// Max fractional digits for floating point values (numpy: precision).
        std::size_t precision = 8;

        /// Tensors with more elements than this are summarised with "..."
        /// (numpy: threshold).
        std::size_t threshold = 1000;

        /// Items kept at the start and end of each summarised dimension
        /// (numpy: edgeitems).
        std::size_t edgeitems = 3;

        /// Max characters per line before wrapping (numpy: linewidth).
        std::size_t linewidth = 75;

        /// Append `shape=(...)`.
        bool show_shape = false;

        /// Append `stride=(...)`.
        bool show_stride = false;

        /// Append `offset=N` (position of the first element in the storage).
        bool show_offset = false;

        /// Append `layout=...` and `contiguous=...`.
        bool show_layout = false;

        /// Options currently attached to `ios`, or the defaults if none.
        static print_option current(std::ios_base& ios);
    };

    namespace detail {
        /// Slot in the stream's pword array reserved for print_options.
        inline int print_options_slot() {
            static const int slot = std::ios_base::xalloc();
            return slot;
        }

        /// Frees (erase) or deep-copies (copyfmt) the options owned by a stream.
        inline void print_options_callback(std::ios_base::event event,
                                           std::ios_base& ios,
                                           int slot) {
            if (event == std::ios_base::erase_event) {
                delete static_cast<print_option*>(ios.pword(slot));
                ios.pword(slot) = nullptr;
            } else if (event == std::ios_base::copyfmt_event) {
                // pword pointers were copied shallowly; give this stream its own.
                if (auto* shared = static_cast<print_option*>(ios.pword(slot))) {
                    ios.pword(slot) = new print_option(*shared);
                }
            }
        }
    }

    inline print_option print_option::current(std::ios_base& ios) {
        const int slot = detail::print_options_slot();
        if (const auto* stored = static_cast<const print_option*>(ios.pword(slot))) {
            return *stored;
        }
        return print_option{};
    }

    /// `std::cout << print_options{...}` attaches the options to the stream.
    inline std::ostream& operator<<(std::ostream& os, const print_option& options) {
        const int slot = detail::print_options_slot();
        void*& cell = os.pword(slot);

        if (cell == nullptr) {
            cell = new print_option(options);
            os.register_callback(&detail::print_options_callback, slot);
        } else {
            *static_cast<print_option*>(cell) = options;
        }
        return os;
    }

    /**
     * @brief Applies options to a stream for one scope, then restores the
     *        previous options.
     *
     * @code
     *   {
     *       cognitive::scoped_print_options guard(std::cout, {.precision = 2});
     *       std::cout << t;
     *   }   // previous options are back here
     * @endcode
     */
    class scoped_print_option {
    public:
        scoped_print_option(std::ostream& os, const print_option& temporary)
            : os_(os), saved_(print_option::current(os)) {
            os_ << temporary;
        }

        scoped_print_option(const scoped_print_option&) = delete;
        scoped_print_option& operator=(const scoped_print_option&) = delete;

        ~scoped_print_option() { os_ << saved_; }

    private:
        std::ostream& os_;
        print_option saved_;
    };

    /// Older spelling, same type.
    using print_options = print_option;
    using scoped_print_options = scoped_print_option;
}
