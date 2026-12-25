#pragma once

#include <string>

#include <cognitive/tensor/definition.hpp>

namespace cognitive {
    /// "(2, 3)", "(3,)" and "()" like a Python tuple.
    inline std::string shape_text(const shape_t& values) {
        std::string text = "(";
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i > 0) text += ", ";
            text += std::to_string(values[i]);
        }
        if (values.size() == 1) text += ",";
        return text + ")";
    }
}
