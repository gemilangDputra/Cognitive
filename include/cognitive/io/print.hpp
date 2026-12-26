#pragma once

#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include <cognitive/tensor/tensor.hpp>
#include <cognitive/io/format.hpp>
#include <cognitive/io/print_options.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/geometry/layout.hpp>

/**
 * @file print.hpp
 * @brief `std::cout << tensor;`
 *
 * Output looks like:
 *
 *     tensor([[1., 2., 3.],
 *             [4., 5., 6.]])
 *
 * and, with `show_shape` / `show_stride` / `show_offset` / `show_layout`:
 *
 *     tensor([[1., 4.],
 *             [2., 5.],
 *             [3., 6.]], shape=(3, 2), stride=(1, 3), offset=0,
 *            layout=row_major, contiguous=false)
 *
 * The elements are read under the storage's read lock, so printing from one
 * thread while others write through views shows a consistent snapshot.
 * Do not print from a thread that still holds a `write_access` to the same
 * storage (the lock is not recursive).
 */

namespace cognitive {
    namespace detail {
        /// The text of any tensor. `data` is host memory laid out as `data_stride` / `data_offset` say;
        /// the attributes describe `t` itself.
        template<typename Tensor, typename T>
        std::ostream& print_tensor(std::ostream& os, const Tensor& t, const T* data, const shape_t& data_stride,
                                   std::size_t data_offset) {
            const print_option options = print_option::current(os);
            const std::string prefix = std::string(Tensor::type_name) + "(";

            std::string text = prefix;
            if (t.size() == 0) {
                text += "[]";
            } else {
                const array_printer<T> printer(data, t.shape(), data_stride, data_offset, options, prefix.size());
                text += printer.render();
            }

            std::vector<std::string> attributes;
            if (options.show_shape || t.size() == 0) {
                attributes.push_back("shape=" + shape_text(t.shape()));
            }
            if (options.show_stride) {
                attributes.push_back("stride=" + shape_text(t.stride()));
            }
            if (options.show_offset) {
                attributes.push_back("offset=" + std::to_string(t.offset()));
            }
            if (options.show_layout) {
                attributes.push_back("layout=" + std::string(to_string(t.layout())));
                attributes.push_back(std::string("contiguous=") +
                                     (properties::is_contiguous(t) ? "true" : "false"));
            }
            if (t.requires_grad()) {
                attributes.push_back(t.is_leaf() ? std::string("requires_grad=true")
                                                 : "grad_fn=<" + std::string(t.grad_fn_name()) + ">");
            }

            // Attributes go after the data, wrapped at `linewidth`, aligned under "[".
            const std::string indent = spaces(prefix.size());
            const auto last_newline = text.rfind('\n');
            std::size_t line_length = last_newline == std::string::npos
                                          ? text.size()
                                          : text.size() - last_newline - 1;
            for (const std::string& attribute : attributes) {
                if (line_length + 2 + attribute.size() > options.linewidth) {
                    text += ",\n" + indent;
                    line_length = indent.size();
                } else {
                    text += ", ";
                    line_length += 2;
                }
                text += attribute;
                line_length += attribute.size();
            }

            text += ")";
            return os << text;
        }
    }

    template<typename T>
    std::ostream& operator<<(std::ostream& os, const tensor<T>& t) {
        if (t.size() == 0) return detail::print_tensor(os, t, static_cast<const T*>(nullptr), t.stride(), 0);
        const auto access = t.request_read();   // held while formatting
        return detail::print_tensor(os, t, access.data(), t.stride(), t.offset());
    }
}
