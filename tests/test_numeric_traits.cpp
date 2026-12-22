// `numeric_traits`: NaN and epsilon come from the type's behaviour, not from `std::numeric_limits`,
// so a user-defined number without a `numeric_limits` specialization still gets NaN propagation
// and a sensible epsilon. Also: embedding ids and optimizers are accepted by behaviour.
#include <cmath>
#include <cstdint>
#include <limits>

#include <cognitive/cognitive.hpp>
#include <cognitive/properties/numeric_traits.hpp>

#include "check.hpp"

namespace p = cognitive::properties;

// A float wrapper that says nothing about itself: no `std::numeric_limits` specialization.
struct plain_real {
    float v{};
    constexpr plain_real() = default;
    constexpr plain_real(float x) : v(x) {}
    constexpr explicit operator float() const { return v; }
    constexpr explicit operator long double() const { return v; }
    friend constexpr plain_real operator+(plain_real a, plain_real b) { return {a.v + b.v}; }
    friend constexpr plain_real operator*(plain_real a, plain_real b) { return {a.v * b.v}; }
    friend constexpr plain_real operator/(plain_real a, plain_real b) { return {a.v / b.v}; }
    friend constexpr bool operator==(plain_real a, plain_real b) { return a.v == b.v; }
    friend constexpr bool operator<(plain_real a, plain_real b) { return a.v < b.v; }
};

// A type with no `==`: it cannot be asked about NaN.
struct opaque {};

// A type that states its facts itself.
struct tagged {
    int v{};
    friend bool operator==(tagged a, tagged b) { return a.v == b.v; }
};
template<>
struct cognitive::properties::numeric_traits<tagged> : cognitive::properties::default_numeric_traits<tagged> {
    static constexpr bool may_be_nan = true;
    static constexpr bool is_nan(const tagged& x) { return x.v < 0; }
    static constexpr tagged epsilon() { return tagged{7}; }
};

int main() {
    // built-in types follow numeric_limits
    static_assert(p::numeric_traits<float>::may_be_nan && p::numeric_traits<double>::may_be_nan);
    static_assert(!p::numeric_traits<int>::may_be_nan);
    static_assert(p::epsilon<float>() == std::numeric_limits<float>::epsilon());
    static_assert(p::epsilon<double>() == std::numeric_limits<double>::epsilon());
    static_assert(p::is_nan(std::numeric_limits<double>::quiet_NaN()));
    static_assert(!p::is_nan(1.5) && !p::is_nan(3));

    // a type without numeric_limits is asked directly
    static_assert(!std::numeric_limits<plain_real>::is_specialized);
    static_assert(p::numeric_traits<plain_real>::may_be_nan);
    CHECK(p::is_nan(plain_real{std::nanf("")}));
    CHECK(!p::is_nan(plain_real{2.0f}));

    // measured epsilon of a float wrapper equals the float's own
    CHECK(static_cast<float>(p::epsilon<plain_real>()) == std::numeric_limits<float>::epsilon());

    // no `==`: never a NaN
    static_assert(!p::numeric_traits<opaque>::may_be_nan);
    CHECK(!p::is_nan(opaque{}));

    // an explicit specialization wins
    CHECK(p::is_nan(tagged{-1}));
    CHECK(!p::is_nan(tagged{1}));
    CHECK(p::epsilon<tagged>().v == 7);

    // NaN propagates through the element-wise functors for the wrapper too
    CHECK(p::is_nan(cognitive::functor::maximum{}(plain_real{std::nanf("")}, plain_real{1.0f})));
    CHECK(p::is_nan(cognitive::functor::minimum{}(plain_real{1.0f}, plain_real{std::nanf("")})));
    CHECK(cognitive::functor::maximum{}(plain_real{1.0f}, plain_real{2.0f}).v == 2.0f);
    return test::exit_code();
}
