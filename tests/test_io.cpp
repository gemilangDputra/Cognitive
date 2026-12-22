// save and load: the exact bytes of a .cten file, round trips for every built-in type, views and layouts,
// files and streams, the codec trait (a custom type), and damaged or mismatching input.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tensor_util.hpp"

using cognitive::layout;
using cognitive::shape_t;
using cognitive::tensor;
namespace io = cognitive::io;
namespace fs = std::filesystem;

// ---- a type with its own codec: variable-size values -------------------------------------------------------
namespace cognitive::io {
    template<>
    struct codec<std::string> {
        static constexpr std::string_view name = "test.string.v1";
        static void encode(const std::string& value, writer& out) { out.string(value); }
        static std::string decode(reader& in) { return in.string(); }
    };
}

// ---- a type without one ------------------------------------------------------------------------------------
struct no_codec {};
static_assert(!io::serializable<no_codec>);
static_assert(io::serializable<float> && io::serializable<double> && io::serializable<bool>);
static_assert(io::serializable<std::int8_t> && io::serializable<std::uint64_t> && io::serializable<long long>);
static_assert(io::fixed_size_serializable<int>);
static_assert(io::serializable<std::string> && !io::fixed_size_serializable<std::string>);

// ---- helpers -----------------------------------------------------------------------------------------------
template<class T>
static std::string to_bytes(const tensor<T>& t) {
    std::ostringstream out(std::ios::binary);
    cognitive::save(t, out);
    return out.str();
}

template<class T>
static tensor<T> from_bytes(const std::string& bytes, layout lay = layout::row_major) {
    std::istringstream in(bytes, std::ios::binary);
    return cognitive::load<T>(in, lay);
}

/// `count` bytes of `value`, least significant first.
static std::string le(std::uint64_t value, std::size_t count) {
    std::string text;
    for (std::size_t i = 0; i < count; ++i) text.push_back(static_cast<char>((value >> (8 * i)) & 0xFF));
    return text;
}

template<class T>
static bool round_trips(const tensor<T>& t) {
    const tensor<T> back = from_bytes<T>(to_bytes(t));
    return back.shape() == t.shape() && test::close(test::flat(back), test::flat(t), 0.0);
}

static tensor<double> sample(shape_t shape, double shift = 0.37) {
    std::size_t n = 1;
    for (auto e : shape) n *= e;
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<double>(i) * 0.9 + shift) * 100.0;
    return tensor<double>::from_flat(std::move(shape), v);
}

int main() {
    cognitive::log::set_level(spdlog::level::off);

    // ---- the exact bytes -------------------------------------------------------------------------------------
    {
        const tensor<std::int32_t> t({{1, 2, 3}, {4, 5, 6}});
        std::string expected;
        expected += std::string("\x43\x54\x45\x4E", 4);           // magic number "CTEN"
        expected += le(1, 2);                                       // version
        expected += le(0, 2);                                       // flags
        expected += le(5, 4) + "int32";                             // element type
        expected += le(2, 4);                                       // rank
        expected += le(2, 8) + le(3, 8);                            // shape
        expected += le(24, 8);                                      // bytes of data
        for (int v = 1; v <= 6; ++v) expected += le(static_cast<std::uint64_t>(v), 4);
        CHECK(to_bytes(t) == expected);
    }
    {
        // floats are written as their IEEE 754 bits; negative integers as two's complement
        const tensor<float> f({1.0f, -2.0f});
        const std::string bytes = to_bytes(f);
        CHECK(bytes.substr(bytes.size() - 8) == le(0x3F800000u, 4) + le(0xC0000000u, 4));
        const tensor<std::int16_t> n({static_cast<std::int16_t>(-2)});
        const std::string nb = to_bytes(n);
        CHECK(nb.substr(nb.size() - 2) == le(0xFFFE, 2));
        const tensor<bool> b({true, false, true});
        const std::string bb = to_bytes(b);
        CHECK(bb.substr(bb.size() - 3) == std::string("\x01\x00\x01", 3));
    }

    // ---- every built-in type comes back equal ----------------------------------------------------------------
    CHECK(round_trips(sample({3, 4})));                                              // double
    CHECK(round_trips(tensor<float>::from_flat({2, 3}, std::vector<float>{0.5f, -1.25f, 3.0e10f, 1.0e-20f, 7.0f, -0.0f})));
    CHECK(round_trips(tensor<std::int8_t>({-128, 0, 127})));
    CHECK(round_trips(tensor<std::uint8_t>({0, 1, 255})));
    CHECK(round_trips(tensor<std::int16_t>({-32768, 0, 32767})));
    CHECK(round_trips(tensor<std::uint16_t>({0, 65535})));
    CHECK(round_trips(tensor<std::int32_t>({std::numeric_limits<std::int32_t>::min(), 0, std::numeric_limits<std::int32_t>::max()})));
    CHECK(round_trips(tensor<std::uint32_t>({0u, 4294967295u})));
    CHECK(round_trips(tensor<std::int64_t>({std::numeric_limits<std::int64_t>::min(), 1, std::numeric_limits<std::int64_t>::max()})));
    CHECK(round_trips(tensor<std::uint64_t>({0u, 18446744073709551615u})));
    CHECK(round_trips(tensor<bool>({true, false, false, true})));
    CHECK(round_trips(sample({2, 3, 4})));                                           // rank 3
    CHECK(round_trips(sample({2, 2, 2, 3})));                                        // rank 4

    // 64-bit integers of either spelling are the same type in a file
    {
        const tensor<std::int64_t> t({5, -6});
        const auto back = from_bytes<long long>(to_bytes(t));
        CHECK(back.at({0}) == 5 && back.at({1}) == -6);
    }

    // ---- floating point is exact, including the special values -----------------------------------------------
    {
        const std::vector<double> specials{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                                           -std::numeric_limits<double>::infinity(), -0.0, std::numeric_limits<double>::denorm_min(),
                                           std::numeric_limits<double>::max(), std::numeric_limits<double>::lowest(), 0.1};
        const auto t = tensor<double>::from_flat({8}, specials);
        const auto back = from_bytes<double>(to_bytes(t));
        bool same_bits = back.shape() == t.shape();
        for (std::size_t i = 0; i < specials.size(); ++i) {
            same_bits = same_bits && std::bit_cast<std::uint64_t>(back.at({i})) == std::bit_cast<std::uint64_t>(specials[i]);
        }
        CHECK(same_bits);
        const auto f = tensor<float>::from_flat({3}, std::vector<float>{std::numeric_limits<float>::quiet_NaN(), -0.0f, std::numeric_limits<float>::denorm_min()});
        const auto fb = from_bytes<float>(to_bytes(f));
        CHECK(std::isnan(fb.at({0})) && std::signbit(fb.at({1})) && fb.at({2}) == std::numeric_limits<float>::denorm_min());
    }

    // ---- shapes: scalar, empty, large ------------------------------------------------------------------------
    {
        const auto scalar = tensor<double>::full({}, 2.5);                  // 0-d
        const auto back = from_bytes<double>(to_bytes(scalar));
        CHECK(back.shape().empty() && back.size() == 1 && back.at({}) == 2.5);

        const auto none = tensor<float>::zeros({0, 3});                      // no elements
        const auto none_back = from_bytes<float>(to_bytes(none));
        CHECK(none_back.shape() == (shape_t{0, 3}) && none_back.size() == 0);

        CHECK(round_trips(sample({100, 100})));
        const auto big = tensor<std::uint8_t>::zeros({1500, 1000});          // 1.5 MB: the loader reads it in several blocks
        CHECK(round_trips(big));
    }

    // ---- views and layouts: the logical content is saved -----------------------------------------------------
    {
        const auto base = sample({4, 5});
        const auto transposed = base.transpose(0, 1);                        // not contiguous
        const auto copy = transposed.copy();
        CHECK(to_bytes(transposed) == to_bytes(copy));
        const auto back = from_bytes<double>(to_bytes(transposed));
        CHECK(back.shape() == (shape_t{5, 4}));
        CHECK(test::close(test::flat(back), test::flat(transposed), 0.0));

        const auto part = base.slice(0, 1, 3).slice(1, cognitive::slice{0, 5, 2});            // rows 1..2, every other column
        CHECK(round_trips(part));
        CHECK(!from_bytes<double>(to_bytes(part)).shares_storage_with(base));

        const auto colmajor = tensor<double>::from_flat({3, 4}, std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, layout::column_major);
        const auto rowmajor = tensor<double>::from_flat({3, 4}, std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        CHECK(to_bytes(colmajor) == to_bytes(rowmajor));                     // the file does not remember the memory layout

        const auto loaded_col = from_bytes<double>(to_bytes(rowmajor), layout::column_major);
        CHECK(loaded_col.layout() == layout::column_major);
        CHECK(test::close(test::flat(loaded_col), test::flat(rowmajor), 0.0));
        CHECK(from_bytes<double>(to_bytes(rowmajor)).layout() == layout::row_major);
    }

    // ---- gradients: not saved, can be requested on load ------------------------------------------------------
    {
        auto w = sample({2, 2});
        w.set_requires_grad(true);
        std::istringstream in(to_bytes(w), std::ios::binary);
        CHECK(!cognitive::load<double>(in).requires_grad());
        std::istringstream in2(to_bytes(w), std::ios::binary);
        CHECK(cognitive::load<double>(in2, cognitive::autograd::requires_grad).requires_grad());
    }

    // ---- streams hold several records ------------------------------------------------------------------------
    {
        const tensor<float> a({1.0f, 2.0f});
        const tensor<std::int32_t> b({{1, 2}, {3, 4}});
        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        cognitive::save(a, stream);
        cognitive::save(b, stream);
        const auto a_back = cognitive::load<float>(stream);
        const auto b_back = cognitive::load<std::int32_t>(stream);
        CHECK(a_back.shape() == a.shape() && test::close(test::flat(a_back), test::flat(a), 0.0));
        CHECK(b_back.shape() == b.shape() && test::close(test::flat(b_back), test::flat(b), 0.0));
        CHECK_THROWS(cognitive::load<float>(stream), std::runtime_error);   // nothing left
    }

    // ---- files ------------------------------------------------------------------------------------------------
    {
        const fs::path dir = fs::temp_directory_path() / "cognitive_test_io";
        fs::remove_all(dir);
        fs::create_directories(dir);
        const auto t = sample({3, 5});

        cognitive::save(t, dir / "weights");                                   // ".cten" is added
        CHECK(fs::exists(dir / "weights.cten"));
        CHECK(!fs::exists(dir / "weights"));
        CHECK(test::close(test::flat(cognitive::load<double>(dir / "weights")), test::flat(t), 0.0));
        CHECK(test::close(test::flat(cognitive::load<double>(dir / "weights.cten")), test::flat(t), 0.0));
        CHECK(test::close(test::flat(cognitive::load<double>((dir / "weights").string())), test::flat(t), 0.0));   // a std::string works too
        CHECK(cognitive::load<double>(dir / "weights", layout::column_major).layout() == layout::column_major);
        CHECK(cognitive::load<double>(dir / "weights", cognitive::autograd::requires_grad).requires_grad());

        cognitive::save(t, dir / "run.1");                                     // another extension: ".cten" is appended
        CHECK(fs::exists(dir / "run.1.cten"));
        cognitive::save(t, dir / "same.cten");
        CHECK(fs::exists(dir / "same.cten") && !fs::exists(dir / "same.cten.cten"));

        // saving again replaces the file
        cognitive::save(tensor<float>({1.0f}), dir / "weights");
        CHECK(cognitive::load<float>(dir / "weights").shape() == (shape_t{1}));

        // inspect: the header without the data
        const io::cten_info info = io::inspect(dir / "same");
        CHECK(info.version == 1 && info.dtype == "float64" && info.shape == (shape_t{3, 5}) && info.data_bytes == 3 * 5 * 8 && info.elements() == 15);

        // the first bytes of the file are the magic number
        {
            std::ifstream f(dir / "same.cten", std::ios::binary);
            char head[4];
            f.read(head, 4);
            CHECK(std::string(head, 4) == "CTEN");
        }

        // errors
        CHECK_THROWS(cognitive::load<double>(dir / "missing"), std::runtime_error);
        CHECK_THROWS(cognitive::save(t, dir / "no_such_folder" / "x"), std::runtime_error);
        CHECK_THROWS(io::inspect(dir / "missing"), std::runtime_error);
        {
            std::ofstream extra(dir / "same.cten", std::ios::binary | std::ios::app);   // garbage after the tensor
            extra << "junk";
        }
        CHECK_THROWS(cognitive::load<double>(dir / "same"), std::runtime_error);
        {
            std::ofstream empty(dir / "empty.cten", std::ios::binary);
        }
        CHECK_THROWS(cognitive::load<double>(dir / "empty"), std::runtime_error);

        fs::remove_all(dir);
    }

    // ---- the wrong element type -------------------------------------------------------------------------------
    {
        const std::string bytes = to_bytes(tensor<float>({1.0f, 2.0f}));
        CHECK_THROWS(from_bytes<double>(bytes), std::invalid_argument);
        CHECK_THROWS(from_bytes<std::int32_t>(bytes), std::invalid_argument);
        CHECK_THROWS(from_bytes<bool>(bytes), std::invalid_argument);
        CHECK(from_bytes<float>(bytes).size() == 2);
    }

    // ---- damaged input ----------------------------------------------------------------------------------------
    {
        const tensor<float> t({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
        const std::string good = to_bytes(t);
        CHECK(from_bytes<float>(good).size() == 6);

        // a file cut short anywhere is an error, never a crash
        for (std::size_t length = 0; length < good.size(); ++length) {
            CHECK_THROWS(from_bytes<float>(good.substr(0, length)), std::runtime_error);
        }

        // offsets in a float32 tensor of shape {2, 3}
        const std::size_t version_at = 4, flags_at = 6, name_len_at = 8, rank_at = 8 + 4 + 7, shape_at = rank_at + 4, bytes_at = shape_at + 16;

        auto with = [&](std::size_t at, std::string_view replacement) {
            std::string bad = good;
            bad.replace(at, replacement.size(), replacement);
            return bad;
        };

        CHECK_THROWS(from_bytes<float>(with(0, "XTEN")), std::runtime_error);                // magic number
        CHECK_THROWS(from_bytes<float>(with(3, "M")), std::runtime_error);
        CHECK_THROWS(from_bytes<float>(with(version_at, le(2, 2))), std::runtime_error);     // newer version
        CHECK_THROWS(from_bytes<float>(with(version_at, le(0, 2))), std::runtime_error);     // version 0 never existed
        CHECK_THROWS(from_bytes<float>(with(flags_at, le(1, 2))), std::runtime_error);       // unknown flags
        CHECK_THROWS(from_bytes<float>(with(name_len_at, le(0, 4))), std::runtime_error);    // empty type name
        CHECK_THROWS(from_bytes<float>(with(name_len_at, le(0xFFFFFFFFu, 4))), std::runtime_error);   // huge type name
        CHECK_THROWS(from_bytes<float>(with(rank_at, le(1000, 4))), std::runtime_error);     // rank beyond the limit
        CHECK_THROWS(from_bytes<float>(with(rank_at, le(5, 4))), std::runtime_error);        // rank 5: the shape reads into the data
        CHECK_THROWS(from_bytes<float>(with(shape_at, le(3, 8))), std::runtime_error);       // 3 x 3 elements, 24 bytes of data
        CHECK_THROWS(from_bytes<float>(with(shape_at, le(0xFFFFFFFFFFFFFFFFull, 8))), std::runtime_error);   // shape overflow
        CHECK_THROWS(from_bytes<float>(with(bytes_at, le(20, 8))), std::runtime_error);      // size of the data does not fit the shape
        CHECK_THROWS(from_bytes<float>(with(bytes_at, le(0xFFFFFFFFFFFFFFF0ull, 8))), std::runtime_error);   // an absurd size

        // a bad version message names the problem
        bool says_version = false;
        try { from_bytes<float>(with(version_at, le(9, 2))); } catch (const std::runtime_error& e) { says_version = std::string(e.what()).find("version 9") != std::string::npos; }
        CHECK(says_version);

        // a text file is not a cten file
        CHECK_THROWS(from_bytes<float>("hello, this is not a tensor"), std::runtime_error);
    }

    // ---- a type with its own codec ---------------------------------------------------------------------------
    {
        const tensor<std::string> words({"a", "", "hello, world", std::string("with\0nul", 8)});
        const std::string bytes = to_bytes(words);
        CHECK(bytes.find("test.string.v1") != std::string::npos);          // the name of the type is in the file
        const auto back = from_bytes<std::string>(bytes);
        CHECK(back.shape() == (shape_t{4}));
        CHECK(back.at({0}) == "a" && back.at({1}).empty() && back.at({2}) == "hello, world" && back.at({3}) == std::string("with\0nul", 8));

        const auto grid = tensor<std::string>::from_flat({2, 2}, std::vector<std::string>{"x", "yy", "zzz", ""});
        const auto grid_back = from_bytes<std::string>(to_bytes(grid));
        CHECK(grid_back.shape() == (shape_t{2, 2}) && grid_back.at({1, 0}) == "zzz");

        // variable-size data cut short is an error
        for (std::size_t length = 0; length < bytes.size(); ++length) {
            CHECK_THROWS(from_bytes<std::string>(bytes.substr(0, length)), std::runtime_error);
        }
        CHECK_THROWS(from_bytes<float>(bytes), std::invalid_argument);       // a string tensor is not a float tensor
        CHECK_THROWS(from_bytes<std::string>(to_bytes(tensor<float>({1.0f}))), std::invalid_argument);
    }

    return test::exit_code();
}
