#pragma once

#include <initializer_list>
#include <type_traits>

namespace cognitive::properties {
    template<typename T, typename Value>
    struct is_tensor_initializer : std::false_type {};
    
    template<typename T>
    struct is_tensor_initializer<T, T> : std::true_type {};

    template<typename T, typename Value>
    struct is_tensor_initializer<T, std::initializer_list<Value>>
        : is_tensor_initializer<T, Value> {};

    template<typename T, typename Value>
    inline constexpr bool is_tensor_initializer_v =
        is_tensor_initializer<T, Value>::value;
    
    template<typename T, typename Value>
    concept tensor_initializer = is_tensor_initializer_v<T, Value>;
}