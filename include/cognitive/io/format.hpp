#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/io/print_options.hpp>
#include <cognitive/properties/is_can_cast.hpp>

/**
 * @file format.hpp
 * @brief numpy-style text layout of a strided array (no tensor types needed).
 *
 * The element formatting rules follow numpy's defaults:
 *  - floats use the fewest digits (up to `precision`) that read back exactly,
 *    are aligned on the decimal point and integral values print as `1.`
 *  - scientific notation is used when the largest value is >= 1e8, or when the
 *    smallest non-zero magnitude is < 1e-4, or when max/min > 1e3
 *  - nan / inf are printed as `nan`, `inf`, `-inf`
 *  - nested brackets are indented so every row lines up under its first `[`
 *  - dimensions longer than `2 * edgeitems` are summarised with `...`
 *    when the tensor has more than `threshold` elements
 */

namespace cognitive::detail {
    inline std::string spaces(std::size_t count) { return std::string(count, ' '); }

    /// snprintf into a std::string.
    template<typename Value>
    std::string c_format(const char* fmt, int digits, Value value) {
        const int needed = std::snprintf(nullptr, 0, fmt, digits, value);
        std::string text(static_cast<std::size_t>(needed > 0 ? needed : 0), '\0');
        std::snprintf(text.data(), text.size() + 1, fmt, digits, value);
        return text;
    }

    template<typename F>
    std::string format_fixed(F value, int digits) {
        if constexpr (std::is_same_v<F, long double>) {
            return c_format("%.*Lf", digits, value);
        } else {
            return c_format("%.*f", digits, static_cast<double>(value));
        }
    }

    template<typename F>
    std::string format_exp(F value, int digits) {
        if constexpr (std::is_same_v<F, long double>) {
            return c_format("%.*Le", digits, value);
        } else {
            return c_format("%.*e", digits, static_cast<double>(value));
        }
    }

    template<typename F>
    F parse_float(const std::string& text) {
        if constexpr (std::is_same_v<F, float>) {
            return std::strtof(text.c_str(), nullptr);
        } else if constexpr (std::is_same_v<F, double>) {
            return std::strtod(text.c_str(), nullptr);
        } else {
            return std::strtold(text.c_str(), nullptr);
        }
    }

    /// Removes trailing zeros of a fractional part: "2500" -> "25".
    inline std::string trim_zeros(std::string digits) {
        while (!digits.empty() && digits.back() == '0') digits.pop_back();
        return digits;
    }

    /**
     * @brief Turns the values that will be shown into one consistent format.
     *
     * Built from every value that is going to be printed (so that column
     * widths and the notation choice are shared), then applied per element.
     */
    template<typename T>
    class element_formatter {
    public:
        element_formatter(const std::vector<T>& shown, const print_option& options)
            : precision_(static_cast<int>(
                  std::min<std::size_t>(options.precision, 60))) {
            if constexpr (std::is_floating_point_v<T>) {
                prepare_float(shown);
            } else {
                prepare_plain(shown);
            }
        }

        std::string operator()(const T& value) const {
            if constexpr (std::is_floating_point_v<T>) {
                return format_float(value);
            } else {
                return pad_left(plain_text(value), width_);
            }
        }

    private:
        // ---------------- integers, bool and any other element type ----------------
        // Duck typing: a type that can be streamed is printed with `<<`;
        // anything else is shown as "<?>" instead of failing to compile.
        static std::string plain_text(const T& value) {
            if constexpr (std::is_same_v<T, bool>) {
                return value ? "true" : "false";
            } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
                return std::to_string(static_cast<long long>(value));
            } else if constexpr (std::is_integral_v<T>) {
                return std::to_string(static_cast<unsigned long long>(value));
            } else if constexpr (properties::can_print<T>) {
                std::ostringstream stream;
                stream << value;
                return stream.str();
            } else {
                return "<?>";
            }
        }

        void prepare_plain(const std::vector<T>& shown) {
            for (const T& value : shown) {
                width_ = std::max(width_, plain_text(value).size());
            }
        }

        // ---------------- floating point ----------------
        /// Fewest fractional digits (<= precision) that parse back exactly,
        /// else `precision` digits with trailing zeros trimmed.
        std::string shortest_fixed(T value) const {
            for (int digits = 0; digits <= precision_; ++digits) {
                std::string text = format_fixed(value, digits);
                if (parse_float<T>(text) == value) return text;
            }
            std::string text = format_fixed(value, precision_);
            const auto dot = text.find('.');
            if (dot == std::string::npos) return text;
            std::string frac = trim_zeros(text.substr(dot + 1));
            text.resize(dot);
            return frac.empty() ? text : text + "." + frac;
        }

        /// Fewest mantissa digits (<= precision) that parse back exactly.
        int shortest_exp_digits(T value) const {
            for (int digits = 0; digits <= precision_; ++digits) {
                if (parse_float<T>(format_exp(value, digits)) == value) return digits;
            }
            return precision_;
        }

        void prepare_float(const std::vector<T>& shown) {
            T largest = 0;
            T smallest = std::numeric_limits<T>::infinity();

            for (T value : shown) {
                if (!std::isfinite(value)) continue;
                const T magnitude = std::fabs(value);
                if (magnitude == 0) continue;
                largest = std::max(largest, magnitude);
                smallest = std::min(smallest, magnitude);
            }

            scientific_ = largest >= T(1e8) ||
                          (largest > 0 &&
                           (smallest < T(1e-4) || largest / smallest > T(1e3)));

            if (scientific_) {
                for (T value : shown) {
                    if (std::isfinite(value)) {
                        exp_digits_ = std::max(exp_digits_, shortest_exp_digits(value));
                    }
                }
                for (T value : shown) width_ = std::max(width_, format_float(value).size());
                return;
            }

            // Fixed notation: align on the decimal point.
            std::size_t non_finite_width = 0;
            for (T value : shown) {
                if (!std::isfinite(value)) {
                    non_finite_width = std::max(non_finite_width, non_finite_text(value).size());
                    continue;
                }
                has_finite_ = true;
                const std::string text = shortest_fixed(value);
                const auto dot = text.find('.');
                const std::size_t int_len = dot == std::string::npos ? text.size() : dot;
                const std::size_t frac_len = dot == std::string::npos ? 0 : text.size() - dot - 1;
                left_width_ = std::max(left_width_, int_len);
                right_width_ = std::max(right_width_, frac_len);
            }
            // nan / inf are right-aligned over the whole "int.frac" column.
            if (has_finite_ && non_finite_width > left_width_ + 1 + right_width_) {
                left_width_ = non_finite_width - 1 - right_width_;
            }
            for (T value : shown) width_ = std::max(width_, format_float(value).size());
        }

        static std::string non_finite_text(T value) {
            if (std::isnan(value)) return "nan";
            return value < 0 ? "-inf" : "inf";
        }

        static std::string pad_left(const std::string& text, std::size_t width) {
            return text.size() >= width ? text : spaces(width - text.size()) + text;
        }

        std::string format_float(T value) const {
            if (!std::isfinite(value)) {
                const std::string text = non_finite_text(value);
                if (scientific_ || !has_finite_) return pad_left(text, width_);
                return pad_left(text, left_width_ + 1 + right_width_);
            }

            if (scientific_) {
                std::string text = format_exp(value, exp_digits_);
                if (exp_digits_ == 0) text.insert(text.find('e'), ".");  // "1.e+10"
                return pad_left(text, width_);
            }

            const std::string text = shortest_fixed(value);
            const auto dot = text.find('.');
            const std::string int_part = dot == std::string::npos ? text : text.substr(0, dot);
            const std::string frac_part = dot == std::string::npos ? "" : text.substr(dot + 1);

            return pad_left(int_part, left_width_) + "." + frac_part +
                   spaces(right_width_ - frac_part.size());
        }

        int precision_;
        std::size_t width_ = 0;
        // floating point only
        bool scientific_ = false;
        bool has_finite_ = false;
        int exp_digits_ = 0;
        std::size_t left_width_ = 0;
        std::size_t right_width_ = 0;
    };

    /**
     * @brief Lays out a strided array as nested brackets, numpy style.
     *
     * `hanging` is the indentation of continuation lines, so the first column
     * of every row lines up under the opening bracket of the whole array.
     */
    template<typename T>
    class array_printer {
    public:
        array_printer(const T* data, const shape_t& shape, const shape_t& stride,
                      std::size_t offset, const print_option& options,
                      std::size_t prefix_length)
            : data_(data), shape_(shape), stride_(stride), offset_(offset),
              options_(options), prefix_length_(prefix_length) {
            std::size_t total = 1;
            for (std::size_t extent : shape_) total *= extent;
            summarise_ = total > options_.threshold;
        }

        std::string render() const {
            std::vector<T> shown;
            collect(0, offset_, shown);
            const element_formatter<T> formatter(shown, options_);

            // numpy: wrap width is linewidth minus the closing ")".
            const std::size_t width = options_.linewidth > 1 ? options_.linewidth - 1 : 1;
            return recurse(0, offset_, spaces(prefix_length_ + 1), width, formatter);
        }

    private:
        static constexpr std::size_t ellipsis = static_cast<std::size_t>(-1);

        /// Indices to show along a dimension; `ellipsis` marks the "...".
        std::vector<std::size_t> items(std::size_t extent) const {
            std::vector<std::size_t> result;
            if (summarise_ && 2 * options_.edgeitems < extent) {
                for (std::size_t i = 0; i < options_.edgeitems; ++i) result.push_back(i);
                result.push_back(ellipsis);
                for (std::size_t i = extent - options_.edgeitems; i < extent; ++i) result.push_back(i);
            } else {
                for (std::size_t i = 0; i < extent; ++i) result.push_back(i);
            }
            return result;
        }

        void collect(std::size_t axis, std::size_t at, std::vector<T>& out) const {
            if (axis == shape_.size()) {
                out.push_back(data_[at]);
                return;
            }
            for (std::size_t item : items(shape_[axis])) {
                if (item != ellipsis) collect(axis + 1, at + item * stride_[axis], out);
            }
        }

        /// Appends `word` to `line`, starting a new line in `text` when full.
        static void extend_line(std::string& text, std::string& line,
                                const std::string& word, std::size_t width,
                                const std::string& hanging) {
            const bool wrap = line.size() + word.size() > width &&
                              line.size() > hanging.size();
            if (wrap) {
                while (!line.empty() && line.back() == ' ') line.pop_back();
                text += line + "\n";
                line = hanging;
            }
            line += word;
        }

        std::string recurse(std::size_t axis, std::size_t at,
                            const std::string& hanging, std::size_t width,
                            const element_formatter<T>& formatter) const {
            const std::size_t axes_left = shape_.size() - axis;
            if (axes_left == 0) return formatter(data_[at]);

            const std::string next_hanging = hanging + " ";
            const std::size_t next_width = width > 1 ? width - 1 : 1;
            const auto indices = items(shape_[axis]);

            std::string text;
            if (axes_left == 1) {
                // Innermost dimension: elements flow left to right, wrapping.
                const std::size_t element_width = width > 1 ? width - 1 : 1;
                std::string line = hanging;
                for (std::size_t k = 0; k < indices.size(); ++k) {
                    const std::string word =
                        indices[k] == ellipsis
                            ? "..."
                            : recurse(axis + 1, at + indices[k] * stride_[axis],
                                      next_hanging, next_width, formatter);
                    extend_line(text, line, word, element_width, hanging);
                    if (k + 1 < indices.size()) line += ", ";
                }
                text += line;
            } else {
                // Outer dimension: one nested block per line, blank lines
                // between blocks of 3-D and higher arrays.
                const std::string separator = "," + std::string(axes_left - 1, '\n');
                for (std::size_t k = 0; k < indices.size(); ++k) {
                    const std::string nested =
                        indices[k] == ellipsis
                            ? "..."
                            : recurse(axis + 1, at + indices[k] * stride_[axis],
                                      next_hanging, next_width, formatter);
                    text += hanging + nested;
                    if (k + 1 < indices.size()) text += separator;
                }
            }

            return "[" + text.substr(hanging.size()) + "]";
        }

        const T* data_;
        const shape_t& shape_;
        const shape_t& stride_;
        std::size_t offset_;
        print_option options_;
        std::size_t prefix_length_;
        bool summarise_ = false;
    };
}
