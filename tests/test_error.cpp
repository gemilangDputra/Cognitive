// The log archive: codes, severities, message format, spdlog routing.
#include <cstddef>
#include <memory>
#include <sstream>
#include <string>

#include <spdlog/sinks/ostream_sink.h>

#include <cognitive/cognitive.hpp>

#include "check.hpp"

using cognitive::shape_t;
using cognitive::tensor;
namespace lg = cognitive::log;

static bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

template<class Exception, class Fn>
static std::string message_of(Fn&& fn) {
    try {
        fn();
    } catch (const Exception& error) {
        return error.what();
    }
    return {};
}

// Catalog sanity (compile time): the severity decides the function you may call.
static_assert(lg::find(lg::code::dim_out_of_range).level == lg::severity::error);
static_assert(lg::find(lg::code::broadcast_write).level == lg::severity::warning);
static_assert(lg::find(lg::code::view_out_of_storage).level == lg::severity::critical);
static_assert(lg::find(lg::code::blas_fallback).level == lg::severity::info);

static void format() {
    lg::set_level(spdlog::level::off);
    tensor<int> a({{1, 2, 3}, {4, 5, 6}});

    // Format: Cognitive <Level> in <place> due to <reason> [<code>]
    const std::string size_error = message_of<std::invalid_argument>(
        [&] { tensor<int>({1, 2, 3}).broadcast_to({4}); });
    CHECK(size_error.rfind("Cognitive Error in expand() due to ", 0) == 0);
    CHECK(contains(size_error, "(3,)") && contains(size_error, "(4,)"));
    CHECK(contains(size_error, "size 3 vs 4 at dimension -1"));
    CHECK(size_error.ends_with("[E0103]"));

    const std::string rank_error = message_of<std::invalid_argument>([&] { a.broadcast_to({4}); });
    CHECK(contains(rank_error, "(2, 3)") && contains(rank_error, "(2 vs 1)"));
    CHECK(rank_error.ends_with("[E0102]"));

    const std::string dim_error = message_of<std::out_of_range>([&] { a.transpose(0, 5); });
    CHECK(dim_error.rfind("Cognitive Error in transpose() due to ", 0) == 0);
    CHECK(contains(dim_error, "dimension 5") && contains(dim_error, "2 dimension(s)"));
    CHECK(dim_error.ends_with("[E0101]"));

    const std::string index_error = message_of<std::out_of_range>([&] { a(0, 9); });
    CHECK(index_error.rfind("Cognitive Error in operator() due to ", 0) == 0);
    CHECK(contains(index_error, "index 9") && contains(index_error, "size 3"));
    CHECK(index_error.ends_with("[E0201]"));

    const std::string binary = message_of<std::invalid_argument>([&] { (void)(a + tensor<int>({1, 2})); });
    CHECK(binary.rfind("Cognitive Error in operator+ due to ", 0) == 0);
    CHECK(contains(binary, "(2, 3) and (2,)"));

    const std::string mm = message_of<std::invalid_argument>([&] { (void)a.matmul(a); });
    CHECK(mm.rfind("Cognitive Error in matmul() due to ", 0) == 0);
    CHECK(contains(mm, "3 == 2") && mm.ends_with("[E0402]"));

    const std::string ro = message_of<std::logic_error>(
        [&] { const tensor<int>& c = a; auto v = c.view(); v.fill(1); });
    CHECK(ro.rfind("Cognitive Error in fill() due to ", 0) == 0 && ro.ends_with("[E0302]"));

    const std::string rs = message_of<std::invalid_argument>([&] { a.transpose(0, 1).reshape({6}); });
    CHECK(contains(rs, "without copying") && rs.ends_with("[E0111]"));

    // The exception type comes from the catalog entry.
    CHECK_THROWS(a.select(0, 9), std::out_of_range);
    CHECK_THROWS(a.reshape({4}), std::invalid_argument);
    CHECK_THROWS(tensor<double>({1.0}).backward(), std::logic_error);   // does not require grad
}

static void critical() {
    lg::set_level(spdlog::level::off);
    const std::string text = message_of<cognitive::critical_error>(
        [] { lg::raise<lg::code::lock_self_deadlock>("demo()"); });
    CHECK(text.rfind("Cognitive Critical in demo() due to ", 0) == 0 && text.ends_with("[C0310]"));
    CHECK(!lg::abort_on_critical());
}

static void logging() {
    std::ostringstream captured;
    auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(captured);
    auto logger = std::make_shared<spdlog::logger>("test", sink);
    logger->set_pattern("%v");
    lg::set_logger(logger);
    lg::set_level(spdlog::level::info);

    tensor<int> a({1, 2, 3});
    try { a.transpose(0, 3); } catch (const std::out_of_range&) {}
    CHECK(contains(captured.str(), "Cognitive Error in transpose() due to dimension 3"));

    // Warning: writing through a broadcast view.
    captured.str("");
    auto b = a.broadcast_to({2, 3});
    b(0, 0) = 7;
    CHECK(contains(captured.str(), "Cognitive Warning in operator() due to "));
    CHECK(contains(captured.str(), "[W0308]"));
    CHECK_EQ(a.at({0}), 7);                       // the shared element did change

    // Error: in-place write autograd cannot record; nothing is written.
    tensor<double> w({1.0, 2.0}, cognitive::autograd::requires_grad);
    tensor<double> plain({1.0, 1.0});
    CHECK_THROWS(w.fill(0.0), std::logic_error);
    CHECK_THROWS(w += 1.0, std::logic_error);
    CHECK_THROWS(w.neg_(), std::logic_error);
    CHECK_THROWS(w.exp_(), std::logic_error);
    auto shared = plain.view();
    CHECK_THROWS(plain += w, std::logic_error);   // `shared` could not be told about the change
    CHECK_EQ(w.at({1}), 2.0);
    CHECK_EQ(plain.at({0}), 1.0);
    captured.str("");
    {
        cognitive::autograd::no_grad_guard guard;   // no graph, so allowed
        w.fill(1.0);
        plain += w;
        CHECK_EQ(shared.at({0}), 2.0);
    }
    CHECK(captured.str().empty());

    // Info and the level filter.
    captured.str("");
    lg::info<lg::code::blas_fallback>("demo()", "(2, 3) x (3, 2)");
    CHECK(contains(captured.str(), "Cognitive Info in demo() due to BLAS cannot use these operand layouts"));
    CHECK(contains(captured.str(), "[I0701]"));

    captured.str("");
    lg::set_level(spdlog::level::err);
    lg::warn<lg::code::broadcast_write>("demo()", 0, 2);
    CHECK(captured.str().empty());

    lg::set_logger(nullptr);                      // back to the default logger
    lg::set_level(spdlog::level::off);
}

int main() {
    format();
    critical();
    logging();
    return test::exit_code();
}
