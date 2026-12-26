// The OpenCL layer: devices, buffers, tasks and their errors. Skips when there is no device.
#include <cognitive/device/opencl/opencl.hpp>

#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "check.hpp"

namespace cl = cognitive::device::opencl;

template<class F>
static bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main() {
    const auto all = cl::devices();
    if (all.empty()) {
        std::puts("no OpenCL device: skipped");
        return 77;
    }
    for (const auto& d : all) std::printf("%s | %s | %s\n", d.platform_name.c_str(), d.name.c_str(), d.version.c_str());

    auto ctx = cl::context::create();
    const std::vector<float> a{0, 1, 2, 3}, b{10, 20, 30, 40};
    cl::buffer<float> x(ctx, a), y(ctx, b), sum(ctx, 4), twice(ctx, 4);
    CHECK(x.read() == a);

    cl::task add(ctx, "basic.cl", "add", "-DT=float");
    cl::task scale(ctx, "basic.cl", "scale", "-DT=float");
    add.run(4, x, y, sum);
    scale.run(4, sum, twice, 2.0f);                       // runs after add: in-order queue
    CHECK((twice.read() == std::vector<float>{20, 42, 64, 86}));
    CHECK(ctx->program("basic.cl", "-DT=float") == ctx->program("basic.cl", "-DT=float"));

    cl::buffer<int> n(ctx, std::vector<int>{1, 2}), m(ctx, 2);
    cl::task(ctx, "basic.cl", "scale", "-DT=int").run(2, n, m, 3);
    CHECK((m.read() == std::vector<int>{3, 6}));

    cl::buffer<float> empty(ctx, 0);
    CHECK(empty.read().empty());

    cl::buffer<float> moved = std::move(x);
    CHECK(moved.read() == a);
    CHECK(x.size() == 0);

    // A buffer keeps its context alive.
    auto other = std::make_unique<cl::buffer<float>>(cl::context::create(), a);
    CHECK(other->read() == a);
    CHECK(throws([&] { add.run(4, *other, y, sum); }));   // another context

    CHECK(throws([&] { add.run(4, x, y); }));             // missing argument
    CHECK(throws([&] { sum.write({1.0f}); }));
    CHECK(throws([&] { cl::task(ctx, "missing.cl", "add"); }));
    CHECK(throws([&] { cl::task(ctx, "basic.cl", "nothing", "-DT=float"); }));
    CHECK(throws([&] { cl::task(ctx, "basic.cl", "add"); }));   // T is not defined: build error
    ctx->finish();
    return test::exit_code();
}
