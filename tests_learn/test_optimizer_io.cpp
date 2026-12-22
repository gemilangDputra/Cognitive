// Saving and loading an optimizer (.copt): the exact bytes, training that continues as if it had never stopped,
// the hyperparameters, files and streams, an optimizer of another kind, and damaged or mismatching input.
#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive_learn/optimizer/adam.hpp>
#include <cognitive_learn/optimizer/rmsprop.hpp>
#include <cognitive_learn/optimizer/copt.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using cognitive::shape_t;
using cognitive::tensor;
namespace opt = cognitive::learn::optimizer;
namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define CHECK_THROWS(expr, ex) do { bool ok_ = false; try { (void)(expr); } catch (const ex&) { ok_ = true; } catch (...) {} \
    if (!ok_) { std::printf("FAIL line %d: %s did not throw %s\n", __LINE__, #expr, #ex); ++failures; } } while (0)

// ---- helpers -----------------------------------------------------------------------------------------------
/// A leaf parameter with the given values.
template<class T>
static tensor<T> make_param(shape_t shape, const std::vector<T>& values) {
    tensor<T> p = tensor<T>::from_flat(std::move(shape), values);
    p.set_requires_grad(true);
    return p;
}

/// The elements of a tensor, row-major.
template<class T>
static std::vector<T> values_of(const tensor<T>& t) {
    std::vector<T> out;
    const std::size_t rank = t.shape().size();
    if (rank == 1) {
        for (std::size_t i = 0; i < t.shape()[0]; ++i) out.push_back(t.at({i}));
    } else {
        for (std::size_t i = 0; i < t.shape()[0]; ++i)
            for (std::size_t j = 0; j < t.shape()[1]; ++j) out.push_back(t.at({i, j}));
    }
    return out;
}

/// loss = sum(p * k) for the next step: dLoss/dp = k, a different k at every step.
template<class T>
static void backward_step(tensor<T>& p, int step) {
    std::size_t n = 1;
    for (auto e : p.shape()) n *= e;
    std::vector<T> k(n);
    for (std::size_t i = 0; i < n; ++i) k[i] = static_cast<T>(0.1 * (static_cast<double>(i) + 1.0) * (1.0 + 0.5 * step) * (step % 2 == 0 ? 1.0 : -0.7));
    tensor<T> kt = tensor<T>::from_flat(p.shape(), k);
    (p * kt).sum().backward();
}

/// Two parameters of different shapes, and an optimizer with both added.
template<class Opt, class T>
struct rig {
    tensor<T> a = make_param<T>({3}, {1, -2, 3});
    tensor<T> b = make_param<T>({2, 2}, {0.5, -0.5, 1.5, 2.5});
    Opt optimizer;

    explicit rig(typename Opt::config_type config) : optimizer(config) {
        optimizer.add_param(a);
        optimizer.add_param(b);
    }

    // The optimizer points at `a` and `b`, so a rig stays where it is built.
    rig(const rig&) = delete;
    rig& operator=(const rig&) = delete;

    void train(int from, int to) {
        for (int step = from; step < to; ++step) {
            backward_step(a, step);
            backward_step(b, step + 3);
            optimizer.step();
            optimizer.zero_grad();
        }
    }

    /// Gives the parameters the values of `source`'s (new leaves; the optimizer keeps pointing at them).
    void copy_values_from(const rig& source) {
        a = make_param<T>(source.a.shape(), values_of(source.a));
        b = make_param<T>(source.b.shape(), values_of(source.b));
    }
};

/// The two parameters of `r` as one list of numbers.
template<class R>
static std::vector<double> numbers(const R& r) {
    std::vector<double> out;
    for (auto v : values_of(r.a)) out.push_back(static_cast<double>(v));
    for (auto v : values_of(r.b)) out.push_back(static_cast<double>(v));
    return out;
}

static std::string le(std::uint64_t value, std::size_t count) {
    std::string text;
    for (std::size_t i = 0; i < count; ++i) text.push_back(static_cast<char>((value >> (8 * i)) & 0xFF));
    return text;
}

template<class Opt>
static std::string to_bytes(const Opt& optimizer) {
    std::ostringstream out(std::ios::binary);
    optimizer.save(out);
    return out.str();
}

template<class Opt>
static void from_bytes(Opt& optimizer, const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary);
    optimizer.load(in);
}

// ---- training resumes exactly where it stopped ------------------------------------------------------------
/// Trains 5 steps, saves, loads into a fresh optimizer (with the wrong hyperparameters) on copied parameters,
/// then trains 5 more steps on both: they must stay identical. A fresh optimizer without the state must differ.
template<class Opt, class T>
static void resumes(typename Opt::config_type config, typename Opt::config_type other_config, bool stateful) {
    rig<Opt, T> original(config);
    original.train(0, 5);

    const std::string bytes = to_bytes(original.optimizer);

    rig<Opt, T> resumed(other_config);
    resumed.copy_values_from(original);
    from_bytes(resumed.optimizer, bytes);

    rig<Opt, T> without_state(config);                             // same values and hyperparameters, no state
    without_state.copy_values_from(original);

    original.train(5, 10);
    resumed.train(5, 10);
    without_state.train(5, 10);

    CHECK(numbers(original) == numbers(resumed));                   // exactly the same numbers
    if (stateful) CHECK(numbers(original) != numbers(without_state));
    else CHECK(numbers(original) == numbers(without_state));
}

int main() {
    cognitive::log::set_level(spdlog::level::off);

    // ---- the exact bytes ---------------------------------------------------------------------------------
    {
        opt::sgd<float> sgd(opt::sgd_config<float>{0.25f, 0.0f});        // no parameters, no state
        std::string expected;
        expected += std::string("\x43\x4F\x50\x54", 4);                    // magic number "COPT"
        expected += le(1, 2) + le(0, 2);                                   // version, flags
        expected += le(3, 4) + "sgd";                                      // the optimizer
        expected += le(7, 4) + "float32";                                  // the element type
        expected += le(2, 4);                                              // two hyperparameters
        expected += le(13, 4) + "learning_rate" + le(0x3FD0000000000000ull, 8);   // 0.25 as float64
        expected += le(8, 4) + "momentum" + le(0, 8);
        expected += le(0, 4);                                              // no parameters
        CHECK(to_bytes(sgd) == expected);

        // with one parameter and momentum, the velocity follows as a slot with a complete .cten record
        tensor<float> p = make_param<float>({2}, {1.0f, 2.0f});
        opt::sgd<float> momentum(opt::sgd_config<float>{0.25f, 0.5f});
        momentum.add_param(p);
        const std::string bytes = to_bytes(momentum);
        const std::size_t slots_at = bytes.find(le(8, 4) + "velocity");
        CHECK(slots_at != std::string::npos);
        CHECK(slots_at >= 4 && bytes.substr(slots_at - 4, 4) == le(1, 4));                 // one slot for the parameter
        CHECK(bytes.substr(slots_at + 12, 4) == "CTEN");                                    // then a .cten record
    }

    // ---- what is in a file: inspect --------------------------------------------------------------------
    {
        rig<opt::adam<float>, float> r(opt::adam_config<float>{0.01f, 0.8f, 0.95f, 1e-6f, 0.02f});
        r.train(0, 2);
        std::istringstream in(to_bytes(r.optimizer), std::ios::binary);
        const opt::copt_info info = opt::read_copt_header(in, "the stream");
        CHECK(info.version == 1 && info.optimizer == "adam" && info.dtype == "float32" && info.parameters == 2);
        CHECK(info.hyperparameters.size() == 5);
        CHECK(info.value_of("learning_rate") == static_cast<double>(0.01f) && info.value_of("beta1") == static_cast<double>(0.8f));
        CHECK(info.value_of("weight_decay") == static_cast<double>(0.02f) && info.value_of("missing", -1.0) == -1.0);
    }

    // ---- training continues as if it had never stopped ---------------------------------------------------
    resumes<opt::sgd<float>, float>(opt::sgd_config<float>{0.05f, 0.9f}, opt::sgd_config<float>{0.5f, 0.0f}, true);
    resumes<opt::sgd<float>, float>(opt::sgd_config<float>{0.05f, 0.0f}, opt::sgd_config<float>{0.5f, 0.9f}, false);   // no momentum: no state
    resumes<opt::adam<float>, float>(opt::adam_config<float>{0.01f, 0.9f, 0.999f, 1e-8f, 0.0f}, opt::adam_config<float>{0.3f, 0.1f, 0.2f, 1e-3f, 0.5f}, true);
    resumes<opt::adam<float>, float>(opt::adam_config<float>{0.01f, 0.9f, 0.999f, 1e-8f, 0.05f}, opt::adam_config<float>{0.3f, 0.1f, 0.2f, 1e-3f, 0.0f}, true);   // AdamW
    resumes<opt::rmsprop<float>, float>(opt::rmsprop_config<float>{0.01f, 0.95f, 1e-8f}, opt::rmsprop_config<float>{0.4f, 0.5f, 1e-2f}, true);
    resumes<opt::sgd<double>, double>(opt::sgd_config<double>{0.05, 0.9}, opt::sgd_config<double>{0.5, 0.0}, true);
    resumes<opt::adam<double>, double>(opt::adam_config<double>{0.01, 0.9, 0.999, 1e-8, 0.0}, opt::adam_config<double>{0.3, 0.1, 0.2, 1e-3, 0.5}, true);

    // the hyperparameters of the file replace those of the optimizer
    {
        rig<opt::adam<float>, float> r(opt::adam_config<float>{0.01f, 0.8f, 0.95f, 1e-6f, 0.02f});
        r.train(0, 3);
        rig<opt::adam<float>, float> fresh(opt::adam_config<float>{});
        fresh.copy_values_from(r);
        from_bytes(fresh.optimizer, to_bytes(r.optimizer));
        const auto& c = fresh.optimizer.config();
        CHECK(c.learning_rate == 0.01f && c.beta1 == 0.8f && c.beta2 == 0.95f && c.eps == 1e-6f && c.weight_decay == 0.02f);
    }
    {
        // momentum is restored too, and with it the velocities of parameters added later by the same optimizer
        rig<opt::sgd<float>, float> r(opt::sgd_config<float>{0.1f, 0.9f});
        r.train(0, 3);
        rig<opt::sgd<float>, float> fresh(opt::sgd_config<float>{0.1f, 0.0f});
        fresh.copy_values_from(r);
        from_bytes(fresh.optimizer, to_bytes(r.optimizer));
        CHECK(fresh.optimizer.config().momentum == 0.9f);
        r.train(3, 6);
        fresh.train(3, 6);
        CHECK(numbers(r) == numbers(fresh));
    }

    // ---- files ---------------------------------------------------------------------------------------------
    {
        const fs::path dir = fs::temp_directory_path() / "cognitive_test_optimizer_io";
        fs::remove_all(dir);
        fs::create_directories(dir);

        rig<opt::adam<float>, float> r(opt::adam_config<float>{0.02f, 0.9f, 0.99f, 1e-7f, 0.1f});
        r.train(0, 4);

        r.optimizer.save(dir / "state");                                  // ".copt" is added
        CHECK(fs::exists(dir / "state.copt") && !fs::exists(dir / "state"));
        r.optimizer.save(dir / "same.copt");
        CHECK(fs::exists(dir / "same.copt") && !fs::exists(dir / "same.copt.copt"));

        for (const char* name : {"state", "state.copt"}) {
            rig<opt::adam<float>, float> fresh(opt::adam_config<float>{});
            fresh.copy_values_from(r);
            fresh.optimizer.load(dir / name);
            CHECK(fresh.optimizer.config().learning_rate == 0.02f);
        }
        {
            rig<opt::adam<float>, float> a(opt::adam_config<float>{});
            a.copy_values_from(r);
            a.optimizer.load((dir / "state").string());                    // a std::string works too
            CHECK(a.optimizer.config().beta2 == 0.99f);
        }

        const opt::copt_info info = opt::inspect_copt(dir / "state");
        CHECK(info.optimizer == "adam" && info.dtype == "float32" && info.parameters == 2 && info.value_of("eps") == static_cast<double>(1e-7f));
        {
            std::ifstream f(dir / "state.copt", std::ios::binary);
            char head[4];
            f.read(head, 4);
            CHECK(std::string(head, 4) == "COPT");
        }

        // saving again replaces the file
        opt::sgd<float> sgd(opt::sgd_config<float>{0.3f, 0.0f});
        sgd.save(dir / "state");
        CHECK(opt::inspect_copt(dir / "state").optimizer == "sgd");

        // errors
        rig<opt::adam<float>, float> target(opt::adam_config<float>{});
        target.copy_values_from(r);
        CHECK_THROWS(target.optimizer.load(dir / "missing"), std::runtime_error);
        CHECK_THROWS(opt::inspect_copt(dir / "missing"), std::runtime_error);
        CHECK_THROWS(target.optimizer.save(dir / "no_such_folder" / "x"), std::runtime_error);
        {
            r.optimizer.save(dir / "junk");
            std::ofstream extra(dir / "junk.copt", std::ios::binary | std::ios::app);   // garbage after the state
            extra << "junk";
        }
        CHECK_THROWS(target.optimizer.load(dir / "junk"), std::runtime_error);
        {
            std::ofstream empty(dir / "empty.copt", std::ios::binary);
        }
        CHECK_THROWS(target.optimizer.load(dir / "empty"), std::runtime_error);

        fs::remove_all(dir);
    }

    // ---- an optimizer of another kind, element type or size is refused, and nothing changes ---------------
    {
        rig<opt::adam<float>, float> adam(opt::adam_config<float>{0.02f, 0.9f, 0.99f, 1e-7f, 0.1f});
        adam.train(0, 3);
        const std::string bytes = to_bytes(adam.optimizer);

        // another kind of optimizer
        rig<opt::sgd<float>, float> sgd(opt::sgd_config<float>{0.1f, 0.9f});
        CHECK_THROWS(from_bytes(sgd.optimizer, bytes), std::invalid_argument);
        rig<opt::rmsprop<float>, float> rms(opt::rmsprop_config<float>{});
        CHECK_THROWS(from_bytes(rms.optimizer, bytes), std::invalid_argument);

        // another element type
        rig<opt::adam<double>, double> wide(opt::adam_config<double>{});
        CHECK_THROWS(from_bytes(wide.optimizer, bytes), std::invalid_argument);

        // another number of parameters
        {
            tensor<float> only = make_param<float>({3}, {1, 2, 3});
            opt::adam<float> few(opt::adam_config<float>{});
            few.add_param(only);
            CHECK_THROWS(from_bytes(few, bytes), std::invalid_argument);
        }

        // another shape: the optimizer keeps its hyperparameters
        {
            tensor<float> a = make_param<float>({3}, {1, 2, 3});
            tensor<float> b = make_param<float>({4}, {1, 2, 3, 4});             // the file has {2, 2}
            opt::adam<float> wrong(opt::adam_config<float>{0.5f, 0.9f, 0.999f, 1e-8f, 0.0f});
            wrong.add_param(a);
            wrong.add_param(b);
            CHECK_THROWS(from_bytes(wrong, bytes), std::invalid_argument);
            CHECK(wrong.config().learning_rate == 0.5f);
        }

        // sgd: a file with momentum does not fit an optimizer whose parameters differ, and the reverse
        {
            rig<opt::sgd<float>, float> a(opt::sgd_config<float>{0.1f, 0.9f});
            a.train(0, 2);
            rig<opt::sgd<float>, float> b(opt::sgd_config<float>{0.1f, 0.0f});
            b.train(0, 2);
            tensor<float> lone = make_param<float>({3}, {1, 2, 3});
            opt::sgd<float> one(opt::sgd_config<float>{0.1f, 0.9f});
            one.add_param(lone);
            CHECK_THROWS(from_bytes(one, to_bytes(a.optimizer)), std::invalid_argument);     // 2 parameters against 1
            CHECK(to_bytes(b.optimizer).size() < to_bytes(a.optimizer).size());              // no velocity, no slots
        }

        // a copt file is not a cten file, and a cten file is not a copt file
        {
            tensor<float> t({1.0f, 2.0f});
            std::ostringstream tensor_file(std::ios::binary);
            cognitive::save(t, tensor_file);
            rig<opt::adam<float>, float> target(opt::adam_config<float>{});
            CHECK_THROWS(from_bytes(target.optimizer, tensor_file.str()), std::runtime_error);
            std::istringstream as_tensor(bytes, std::ios::binary);
            CHECK_THROWS(cognitive::load<float>(as_tensor), std::runtime_error);
        }
    }

    // ---- damaged input: nothing changes, nothing crashes ---------------------------------------------------
    {
        rig<opt::adam<float>, float> adam(opt::adam_config<float>{0.02f, 0.9f, 0.99f, 1e-7f, 0.1f});
        adam.train(0, 3);
        const std::string good = to_bytes(adam.optimizer);

        rig<opt::adam<float>, float> target(opt::adam_config<float>{0.5f, 0.9f, 0.999f, 1e-8f, 0.0f});
        target.copy_values_from(adam);
        from_bytes(target.optimizer, good);                                          // the good file loads
        CHECK(target.optimizer.config().learning_rate == 0.02f);

        // a file cut short anywhere is an error
        for (std::size_t length = 0; length < good.size(); ++length) {
            rig<opt::adam<float>, float> t(opt::adam_config<float>{0.5f, 0.9f, 0.999f, 1e-8f, 0.0f});
            t.copy_values_from(adam);
            CHECK_THROWS(from_bytes(t.optimizer, good.substr(0, length)), std::runtime_error);
            CHECK(t.optimizer.config().learning_rate == 0.5f);                        // and the optimizer is untouched
        }

        auto with = [&](std::size_t at, const std::string& replacement) {
            std::string bad = good;
            bad.replace(at, replacement.size(), replacement);
            return bad;
        };
        rig<opt::adam<float>, float> victim(opt::adam_config<float>{0.5f, 0.9f, 0.999f, 1e-8f, 0.0f});

        CHECK_THROWS(from_bytes(victim.optimizer, with(0, "XOPT")), std::runtime_error);        // magic number
        CHECK_THROWS(from_bytes(victim.optimizer, with(4, le(2, 2))), std::runtime_error);       // newer version
        CHECK_THROWS(from_bytes(victim.optimizer, with(4, le(0, 2))), std::runtime_error);       // version 0
        CHECK_THROWS(from_bytes(victim.optimizer, with(6, le(1, 2))), std::runtime_error);       // unknown flags
        CHECK_THROWS(from_bytes(victim.optimizer, with(8, le(0, 4))), std::runtime_error);       // empty optimizer name
        CHECK_THROWS(from_bytes(victim.optimizer, with(8, le(0xFFFFFFFFu, 4))), std::runtime_error);   // huge name
        CHECK(victim.optimizer.config().learning_rate == 0.5f);

        // a learning rate that is not a positive number, written into the file
        {
            const std::size_t at = good.find("learning_rate") + 13;
            const double negative = -0.5;
            std::uint64_t bits;
            static_assert(sizeof bits == sizeof negative);
            std::memcpy(&bits, &negative, sizeof bits);
            CHECK_THROWS(from_bytes(victim.optimizer, with(at, le(bits, 8))), std::invalid_argument);
            CHECK(victim.optimizer.config().learning_rate == 0.5f);
        }

        CHECK_THROWS(from_bytes(victim.optimizer, "hello, this is not an optimizer"), std::runtime_error);
    }

    if (failures == 0) {
        std::printf("optimizer io checks passed\n");
        return 0;
    }
    std::printf("%d check(s) failed\n", failures);
    return 1;
}
