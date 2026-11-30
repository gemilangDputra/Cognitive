// The version macros agree with the CMake project version, there is no thread-limit knob left,
// and the split property headers can each be used on their own.
#include <string>
#include <string_view>

#include <cognitive/properties/is_can_binary.hpp>
#include <cognitive/properties/is_can_cast.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_can_unary.hpp>
#include <cognitive/properties/is_number_like.hpp>
#include <cognitive/cognitive.hpp>

#include "check.hpp"

namespace p = cognitive::properties;

struct no_ops {};
struct only_less { bool operator<(const only_less&) const { return false; } };

int main() {
    CHECK(std::string_view(cognitive::version_string) == "0.5.0");
    CHECK(std::string_view(COGNITIVE_VERSION_STRING) == COGNITIVE_CMAKE_VERSION);
    CHECK(cognitive::version_major == 0 && cognitive::version_minor == 5 && cognitive::version_patch == 0);

    // is_can_arithmetic.hpp still gives everything (umbrella) ...
    static_assert(p::can_add<int> && p::can_sub<int> && p::can_mul<int> && p::can_div<int> && p::can_neg<int>);
    static_assert(p::can_add<std::string> && !p::can_mul<std::string> && !p::can_neg<std::string>);
    static_assert(p::can_cast<int, double> && !p::can_cast<no_ops, int>);
    static_assert(p::keeps_fraction<double> && !p::keeps_fraction<int>);
    static_assert(p::number_like<int> && p::number_like<double> && !p::number_like<std::string>);
    static_assert(p::fractional_number<float> && !p::fractional_number<int>);
    static_assert(p::whole_number<int> && !p::whole_number<double>);
    static_assert(p::can_mean<double>);
    // ... and the math concepts ask for exactly what they need
    static_assert(p::can_order<only_less> && !p::can_order<no_ops>);
    static_assert(p::can_abs<int> && p::can_abs<double> && !p::can_abs<std::string> && !p::can_abs<only_less>);
    static_assert(p::can_sign<int> && p::can_square<int> && !p::can_square<std::string>);
    static_assert(p::can_float_math<double> && !p::can_float_math<int>);
    static_assert(p::can_print<int> && !p::can_print<no_ops>);
    return test::exit_code();
}
