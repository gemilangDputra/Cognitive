#pragma once

/**
 * @file tensor/tensor_opencl.hpp
 * @brief `tensor<T, device::kind::opencl>`: a tensor in OpenCL device memory.
 *
 *     using gpu_tensor = cognitive::tensor<float, cognitive::device::kind::opencl>;
 *     gpu_tensor a({1.f, 2.f, 3.f});
 *     gpu_tensor b = (a * 2.f).exp();   // queued: returns before the device has run it
 *     std::cout << b;                   // waits, copies to the host, prints
 *
 * How it differs from the CPU tensor:
 *  - Computing functions only queue a kernel on an in-order queue and return. Whatever reads a value on the
 *    host (`at`, `item`, `t(i, j)`, `to_host`, `<<`) and `wait()` blocks until the queued work is done.
 *  - Data moves between devices only explicitly: `from_host` / `to_host` make a new tensor.
 *  - A backend (`matmul<backend::blas>`) is accepted and ignored.
 *  - Autograd works as on the CPU (`requires_grad`, `backward`, `grad`) and runs on the device, for float and
 *    double. In-place writes on a tensor that requires grad are refused while grad mode is on. No overflow or division-by-zero checks: the device cannot report them.
 *  - Elements: integers (not bool), float, double (the device needs cl_khr_fp64).
 *  - There is no bool on the device: comparisons and logic return `tensor<std::uint8_t>` with 1 / 0
 *    (`mask_type`). `sum()` of a mask wraps at 255: count with `mask.astype<std::int64_t>().sum()`.
 *  - At most 8 dimensions.
 *  - Comparisons, argmax, norms, `cat` / `stack` and `diag` are in tensor/opencl_ops.hpp.
 *
 * Operators are members (friends) here; the free functions of ops/opencl.hpp come with this header.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/autograd/record.hpp>
#include <cognitive/tensor/scalar.hpp>
#include <cognitive/tensor/declaration.hpp>
#include <cognitive/kernel/opencl/opencl.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/geometry/matmul_plan.hpp>
#include <cognitive/geometry/reshape.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/geometry/views.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <utility>
#include <vector>

namespace cognitive {
    template<typename T>
    class tensor<T, cognitive::device::kind::opencl> {
        static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !std::is_same_v<T, long double>,
                      "OpenCL tensors hold integers (not bool), float or double");

    public:
        using value_type = T;
        using host_type = cognitive::tensor<T, cognitive::device::kind::cpu>;
        using context_type = std::shared_ptr<cognitive::device::opencl::context>;

        /// What comparisons and logic return: 1 for true, 0 for false.
        using mask_type = cognitive::tensor<std::uint8_t, cognitive::device::kind::opencl>;
        /// What `argmax` / `argmin` return.
        using index_type = cognitive::tensor<std::int64_t, cognitive::device::kind::opencl>;

        static constexpr std::string_view type_name = "tensor";
        static constexpr cognitive::device::kind device() noexcept { return cognitive::device::kind::opencl; }

        // ---- construction ----------------------------------------------
        tensor(detail::nested_list_t<T, 1> values, cognitive::layout lay = cognitive::layout::row_major)
            : tensor(from_host(host_type(values, lay))) {}
        tensor(detail::nested_list_t<T, 2> values, cognitive::layout lay = cognitive::layout::row_major)
            : tensor(from_host(host_type(values, lay))) {}
        tensor(detail::nested_list_t<T, 3> values, cognitive::layout lay = cognitive::layout::row_major)
            : tensor(from_host(host_type(values, lay))) {}
        tensor(detail::nested_list_t<T, 4> values, cognitive::layout lay = cognitive::layout::row_major)
            : tensor(from_host(host_type(values, lay))) {}

        // The same, and the tensor starts tracking gradients.
#define COGNITIVE_CL_LEAF_CTOR(N)                                                                  \
        tensor(detail::nested_list_t<T, N> values, autograd::requires_grad_t,                      \
               cognitive::layout lay = cognitive::layout::row_major)                               \
            : tensor(values, lay) { set_requires_grad(true); }
        COGNITIVE_CL_LEAF_CTOR(1)
        COGNITIVE_CL_LEAF_CTOR(2)
        COGNITIVE_CL_LEAF_CTOR(3)
        COGNITIVE_CL_LEAF_CTOR(4)
#undef COGNITIVE_CL_LEAF_CTOR

        /// Another handle on the same device memory and graph node.
        tensor(const tensor&) = default;
        tensor& operator=(const tensor&) = default;
        /// A moved-from tensor is empty, 1-d of shape (0).
        tensor(tensor&& other) noexcept
            : geo_(std::exchange(other.geo_, geometry{{0}, {1}, 0})),
              size_(std::exchange(other.size_, 0)),
              layout_(other.layout_),
              read_only_(std::exchange(other.read_only_, false)),
              data_(std::move(other.data_)),
              grad_fn_(std::move(other.grad_fn_)) {}
        tensor& operator=(tensor&& other) noexcept {
            if (this != &other) {
                geo_ = std::exchange(other.geo_, geometry{{0}, {1}, 0});
                size_ = std::exchange(other.size_, 0);
                layout_ = other.layout_;
                read_only_ = std::exchange(other.read_only_, false);
                data_ = std::move(other.data_);
                grad_fn_ = std::move(other.grad_fn_);
            }
            return *this;
        }

        // ---- factories -------------------------------------------------
        /// Uninitialised elements on the default context.
        static tensor empty(shape_t shape, cognitive::layout lay = cognitive::layout::row_major) {
            return tensor(cognitive::device::opencl::default_context(), std::move(shape), lay);
        }
        static tensor full(shape_t shape, const T& value, cognitive::layout lay = cognitive::layout::row_major) {
            tensor out = empty(std::move(shape), lay);
            out.fill(value);
            return out;
        }
        static tensor zeros(shape_t shape, cognitive::layout lay = cognitive::layout::row_major) {
            return full(std::move(shape), T{}, lay);
        }
        static tensor ones(shape_t shape, cognitive::layout lay = cognitive::layout::row_major) {
            return full(std::move(shape), T{1}, lay);
        }
        /// Same shape, layout and context as `other`.
        static tensor empty_like(const tensor& other) {
            return tensor(other.context(), other.shape(), other.layout_);
        }
        static tensor full_like(const tensor& other, const T& value) {
            tensor out = empty_like(other);
            out.fill(value);
            return out;
        }
        static tensor zeros_like(const tensor& other) { return full_like(other, T{}); }
        static tensor ones_like(const tensor& other) { return full_like(other, T{1}); }

        /// Copies a CPU tensor to the device (blocks until the elements are written).
        static tensor from_host(const host_type& host) {
            tensor out = empty(host.shape(), host.layout());
            if (out.size_ == 0) return out;
            std::vector<T> raw(out.size_);
            {
                const auto access = host.request_read();
                const T* from = access.data();
                detail::for_each_offset(out.geo_.shape,
                                        [&](std::size_t to, std::size_t at) { raw[to] = from[at]; },
                                        detail::operand{&out.geo_.stride, 0},
                                        detail::operand{&host.stride(), host.offset()});
            }
            out.data_->write(raw);
            return out;
        }
        static tensor from_flat(shape_t shape, std::span<const T> values,
                                cognitive::layout lay = cognitive::layout::row_major) {
            return from_host(host_type::from_flat(std::move(shape), values, lay));
        }

        // Generated on the host, then copied.
        static tensor eye(std::size_t n) { return from_host(host_type::eye(n)); }
        static tensor eye(std::size_t n, std::size_t m, std::ptrdiff_t k = 0) {
            return from_host(host_type::eye(n, m, k));
        }
        static tensor arange(T stop) { return from_host(host_type::arange(stop)); }
        static tensor arange(T start, T stop, T step = T{1}) { return from_host(host_type::arange(start, stop, step)); }
        static tensor linspace(T start, T stop, std::size_t num, bool endpoint = true) {
            return from_host(host_type::linspace(start, stop, num, endpoint));
        }
        static tensor rand(shape_t shape) requires properties::fractional_number<T> {
            return from_host(host_type::rand(std::move(shape)));
        }
        static tensor randn(shape_t shape) requires properties::fractional_number<T> {
            return from_host(host_type::randn(std::move(shape)));
        }

        // The factories as gradient-tracking leaves.
        static tensor empty(shape_t shape, autograd::requires_grad_t, cognitive::layout lay = cognitive::layout::row_major) {
            return as_leaf(empty(std::move(shape), lay));
        }
        static tensor full(shape_t shape, const T& value, autograd::requires_grad_t,
                           cognitive::layout lay = cognitive::layout::row_major) {
            return as_leaf(full(std::move(shape), value, lay));
        }
        static tensor zeros(shape_t shape, autograd::requires_grad_t, cognitive::layout lay = cognitive::layout::row_major) {
            return as_leaf(zeros(std::move(shape), lay));
        }
        static tensor ones(shape_t shape, autograd::requires_grad_t, cognitive::layout lay = cognitive::layout::row_major) {
            return as_leaf(ones(std::move(shape), lay));
        }
        static tensor from_host(const host_type& host, autograd::requires_grad_t) { return as_leaf(from_host(host)); }
        static tensor from_flat(shape_t shape, std::span<const T> values, autograd::requires_grad_t,
                                cognitive::layout lay = cognitive::layout::row_major) {
            return as_leaf(from_flat(std::move(shape), values, lay));
        }
        static tensor rand(shape_t shape, autograd::requires_grad_t) requires properties::fractional_number<T> {
            return as_leaf(rand(std::move(shape)));
        }
        static tensor randn(shape_t shape, autograd::requires_grad_t) requires properties::fractional_number<T> {
            return as_leaf(randn(std::move(shape)));
        }

        // ---- autograd (autograd/opencl.hpp) ----------------------
        bool requires_grad() const noexcept { return grad_fn_ != nullptr; }
        bool is_leaf() const noexcept { return !grad_fn_ || grad_fn_->is_leaf(); }
        void set_requires_grad(bool enable);
        /// Accumulated gradient of a leaf (in device memory) as a const view; empty if none yet.
        std::optional<tensor> grad() const;
        void zero_grad();
        std::string_view grad_fn_name() const noexcept;
        /// Queues the backward pass; reading a gradient waits for it.
        void backward(bool retain_graph = false) requires properties::fractional_number<T>;
        void backward(const tensor& grad, bool retain_graph = false) requires properties::fractional_number<T>;

        // ---- metadata --------------------------------------------------
        const shape_t& shape() const noexcept { return geo_.shape; }
        const shape_t& stride() const noexcept { return geo_.stride; }
        std::size_t size() const noexcept { return size_; }
        std::size_t ndim() const noexcept { return geo_.shape.size(); }
        std::size_t offset() const noexcept { return geo_.offset; }
        cognitive::layout layout() const noexcept { return layout_; }
        bool is_read_only() const noexcept { return read_only_; }
        const void* storage_id() const noexcept { return data_.get(); }
        bool shares_storage_with(const tensor& other) const noexcept { return data_ && data_ == other.data_; }
        /// The OpenCL context holding the elements.
        const context_type& context() const {
            require_storage("context()");
            return data_->owner();
        }
        /// Blocks until everything queued on this tensor's context has run.
        void wait() const { context()->finish(); }

        // ---- reading on the host (all of these block) ------------------
        /// A CPU copy with the same shape and layout.
        host_type to_host() const {
            host_type out = host_type::empty(geo_.shape, layout_);
            if (size_ == 0) return out;
            require_storage("to_host()");
            const std::vector<T> raw = data_->read(geo_.offset, extent_end(geo_) - geo_.offset);
            auto access = out.request_write();
            T* to = access.data();
            detail::for_each_offset(geo_.shape, [&](std::size_t at, std::size_t from) { to[at] = raw[from]; },
                                    detail::operand{&out.stride(), 0}, detail::operand{&geo_.stride, 0});
            return out;
        }
        T at(std::initializer_list<std::size_t> indices) const {
            shape::require_index_count(indices.size(), geo_.shape, "at()");
            std::size_t position = geo_.offset;
            std::size_t dim = 0;
            for (std::size_t index : indices) {
                if (index >= geo_.shape[dim]) {
                    log::raise<log::code::at_out_of_range>("at()", index, dim, geo_.shape[dim]);
                }
                position += index * geo_.stride[dim];
                ++dim;
            }
            return element(position);
        }
        T item() const {
            if (size_ != 1) log::raise<log::code::item_count>("item()", size_, shape_text(geo_.shape));
            return element(geo_.offset);
        }
        /// `t(i, j)`: the value. With a slice: a view. There is no element reference; to write,
        /// use `fill` on a view (`t.select(0, i).fill(v)`).
        template<class... Idx>
            requires (sizeof...(Idx) > 0 && (detail::index_like<Idx> && ...))
        auto operator()(const Idx&... idx) { return index_with(read_only_, idx...); }
        template<class... Idx>
            requires (sizeof...(Idx) > 0 && (detail::index_like<Idx> && ...))
        auto operator()(const Idx&... idx) const { return index_with(true, idx...); }

        // ---- views: share the memory, queue nothing ----------------------
        tensor view() { return derive([](const geometry& g) { return g; }, read_only_, "View"); }
        tensor view() const { return derive([](const geometry& g) { return g; }, true, "View"); }
        tensor as_const() const { return view(); }
#define COGNITIVE_CL_VIEW(NAME, PARAMS, BODY)                                                      \
        tensor NAME PARAMS { return derive([&](const geometry& g) { return BODY; }, read_only_, #NAME); } \
        tensor NAME PARAMS const { return derive([&](const geometry& g) { return BODY; }, true, #NAME); }

        COGNITIVE_CL_VIEW(transpose, (std::ptrdiff_t d0, std::ptrdiff_t d1), shape::transpose(g, d0, d1, "transpose()"))
        COGNITIVE_CL_VIEW(permute, (std::span<const std::ptrdiff_t> dims), shape::permute(g, dims, "permute()"))
        COGNITIVE_CL_VIEW(slice, (std::ptrdiff_t dim, const cognitive::slice& range),
                          shape::slice_dim(g, dim, range, "slice()"))
        COGNITIVE_CL_VIEW(slice, (std::ptrdiff_t dim, std::size_t begin, std::size_t end),
                          shape::slice_range_dim(g, dim, begin, end, "slice()"))
        COGNITIVE_CL_VIEW(select, (std::ptrdiff_t dim, std::ptrdiff_t index), shape::select(g, dim, index, "select()"))
        COGNITIVE_CL_VIEW(unsqueeze, (std::ptrdiff_t dim), shape::unsqueeze(g, dim, "unsqueeze()"))
        COGNITIVE_CL_VIEW(squeeze, (), shape::squeeze(g))
        COGNITIVE_CL_VIEW(squeeze, (std::ptrdiff_t dim), shape::squeeze(g, dim, "squeeze()"))
        COGNITIVE_CL_VIEW(diagonal, (std::ptrdiff_t k = 0), shape::diagonal(g, k, "diagonal()"))
        COGNITIVE_CL_VIEW(expand, (const shape_t& target), shape::expand(g, target, "expand()"))
        COGNITIVE_CL_VIEW(broadcast_to, (const shape_t& target), shape::expand(g, target, "expand()"))
        COGNITIVE_CL_VIEW(reshape, (std::span<const std::ptrdiff_t> spec), shape::reshape(g, spec, "reshape()"))
        COGNITIVE_CL_VIEW(flatten, (std::ptrdiff_t start = 0, std::ptrdiff_t end = -1),
                          shape::flatten(g, start, end, "flatten()"))
#undef COGNITIVE_CL_VIEW

        tensor permute(std::initializer_list<std::ptrdiff_t> dims) {
            return permute(std::span<const std::ptrdiff_t>(dims.begin(), dims.size()));
        }
        tensor permute(std::initializer_list<std::ptrdiff_t> dims) const {
            return permute(std::span<const std::ptrdiff_t>(dims.begin(), dims.size()));
        }
        tensor reshape(std::initializer_list<std::ptrdiff_t> spec) {
            return reshape(std::span<const std::ptrdiff_t>(spec.begin(), spec.size()));
        }
        tensor reshape(std::initializer_list<std::ptrdiff_t> spec) const {
            return reshape(std::span<const std::ptrdiff_t>(spec.begin(), spec.size()));
        }

        // ---- writing and copying (queued) --------------------------------
        void fill(const T& value) {
            require_storage("fill()");
            if (read_only_) log::raise<log::code::read_only_write>("fill()");
            require_not_recorded("fill()");
            if (size_ == 0) return;
            data_->mark_modified();
            detail::cl::kernel<T>(context(), "fill").run(
                size_, *data_, value, static_cast<cl_uint>(ndim()), pack(geo_.shape), pack(geo_.stride),
                static_cast<cl_ulong>(geo_.offset));
        }
        tensor copy() const {
            tensor out = empty_like(*this);
            run_unary(*this, out, detail::cl::unary_op::identity);
            record_copy(out);
            return out;
        }
        /// Same memory, cut from the graph.
        tensor detach() const {
            tensor out(*this);
            out.grad_fn_.reset();
            return out;
        }

        // ---- element-wise math (queued) ----------------------------------
#define COGNITIVE_CL_UNARY(NAME, OP, CONSTRAINT)                                                   \
        tensor NAME() const requires CONSTRAINT { return map(detail::cl::unary_op::OP); }          \
        tensor& NAME##_() requires CONSTRAINT { return map_(detail::cl::unary_op::OP, #NAME "_()"); }

        COGNITIVE_CL_UNARY(neg, neg, std::is_arithmetic_v<T>)
        COGNITIVE_CL_UNARY(abs, abs, std::is_arithmetic_v<T>)
        COGNITIVE_CL_UNARY(sign, sign, std::is_arithmetic_v<T>)
        COGNITIVE_CL_UNARY(square, square, std::is_arithmetic_v<T>)
        COGNITIVE_CL_UNARY(sqrt, sqrt, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(exp, exp, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(log, log, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(floor, floor, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(ceil, ceil, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(trunc, trunc, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(round, round, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(sin, sin, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(cos, cos, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(tan, tan, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(asin, asin, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(acos, acos, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(atan, atan, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(sinh, sinh, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(cosh, cosh, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(tanh, tanh, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(asinh, asinh, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(acosh, acosh, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(atanh, atanh, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(cbrt, cbrt, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(rsqrt, rsqrt, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(reciprocal, reciprocal, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(log2, log2, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(log10, log10, std::is_floating_point_v<T>)
        COGNITIVE_CL_UNARY(exp2, exp2, std::is_floating_point_v<T>)
#undef COGNITIVE_CL_UNARY

        tensor maximum(const tensor& other) const { return zip(*this, other, detail::cl::binary_op::maximum, "maximum()"); }
        tensor minimum(const tensor& other) const { return zip(*this, other, detail::cl::binary_op::minimum, "minimum()"); }
        tensor pow(const tensor& exponent) const requires std::is_floating_point_v<T> {
            return zip(*this, exponent, detail::cl::binary_op::pow, "pow()");
        }
        tensor clamp_min(const T& lo) const { return clamp_between(&lo, nullptr); }
        tensor clamp_max(const T& hi) const { return clamp_between(nullptr, &hi); }
        tensor clamp(const T& lo, const T& hi) const {
            if (hi < lo) log::raise<log::code::opencl_usage>("clamp()", "the lower bound is above the upper bound");
            return clamp_between(&lo, &hi);
        }

        // ---- maximum / minimum / pow with a number -----------------------
#define COGNITIVE_CL_SCALAR_MEMBER(NAME, CONSTRAINT)                                               \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && CONSTRAINT)      \
        tensor NAME(const S& s) const {                                                            \
            return NAME(full_on(context(), detail::scalar_to<T>(s, #NAME "()")));                  \
        }
        COGNITIVE_CL_SCALAR_MEMBER(maximum, std::is_arithmetic_v<T>)
        COGNITIVE_CL_SCALAR_MEMBER(minimum, std::is_arithmetic_v<T>)
        COGNITIVE_CL_SCALAR_MEMBER(pow, std::is_floating_point_v<T>)
#undef COGNITIVE_CL_SCALAR_MEMBER
        tensor& pow_(const tensor& exponent) requires std::is_floating_point_v<T> {
            return zip_(exponent, detail::cl::binary_op::pow, "pow_()");
        }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && std::is_floating_point_v<T>)
        tensor& pow_(const S& s) { return pow_(full_on(context(), detail::scalar_to<T>(s, "pow_()"))); }

        // ---- comparisons and logic (tensor/opencl_ops.hpp) ---------------
        // Broadcast like arithmetic. A number is compared by its value (`ints < 2.5` is not truncated).
#define COGNITIVE_CL_COMPARE(SYMBOL, OP)                                                           \
        friend mask_type operator SYMBOL(const tensor& a, const tensor& b) {                       \
            return compare(a, b, detail::cl::compare_op::OP, "operator" #SYMBOL);                  \
        }                                                                                          \
        template<class S> requires std::is_arithmetic_v<S>                                         \
        friend mask_type operator SYMBOL(const tensor& a, const S& s) {                            \
            return compare_scalar(a, s, detail::cl::compare_op::OP, "operator" #SYMBOL);           \
        }                                                                                          \
        template<class S> requires std::is_arithmetic_v<S>                                         \
        friend mask_type operator SYMBOL(const S& s, const tensor& a) {                            \
            return compare_scalar(a, s, detail::cl::mirrored(detail::cl::compare_op::OP),          \
                                  "operator" #SYMBOL);                                             \
        }
        COGNITIVE_CL_COMPARE(==, equal)
        COGNITIVE_CL_COMPARE(!=, not_equal)
        COGNITIVE_CL_COMPARE(<, less)
        COGNITIVE_CL_COMPARE(>, greater)
        COGNITIVE_CL_COMPARE(<=, less_equal)
        COGNITIVE_CL_COMPARE(>=, greater_equal)
#undef COGNITIVE_CL_COMPARE

        // `&&` / `||` / `!` use the truth value (non-zero); both sides are always evaluated.
#define COGNITIVE_CL_LOGIC(SYMBOL, OP)                                                             \
        friend mask_type operator SYMBOL(const tensor& a, const tensor& b) {                       \
            return compare(a, b, detail::cl::compare_op::OP, "operator" #SYMBOL);                  \
        }                                                                                          \
        template<class S> requires std::is_arithmetic_v<S>                                         \
        friend mask_type operator SYMBOL(const tensor& a, const S& s) {                            \
            return compare(a, full_on(a.context(), static_cast<T>(static_cast<bool>(s))),          \
                           detail::cl::compare_op::OP, "operator" #SYMBOL);                        \
        }                                                                                          \
        template<class S> requires std::is_arithmetic_v<S>                                         \
        friend mask_type operator SYMBOL(const S& s, const tensor& a) { return a SYMBOL s; }
        COGNITIVE_CL_LOGIC(&&, logical_and)
        COGNITIVE_CL_LOGIC(||, logical_or)
#undef COGNITIVE_CL_LOGIC
        friend mask_type operator!(const tensor& a) {
            return compare(a, full_on(a.context(), T{}), detail::cl::compare_op::equal, "operator!");
        }

        // `&` `|` `^`: integers (and masks), keep the element type.
#define COGNITIVE_CL_BITWISE(SYMBOL, OP)                                                           \
        friend tensor operator SYMBOL(const tensor& a, const tensor& b) requires std::is_integral_v<T> { \
            return zip(a, b, detail::cl::binary_op::OP, "operator" #SYMBOL);                       \
        }                                                                                          \
        template<class S>                                                                          \
            requires (std::is_integral_v<T> && !properties::tensor_like<S> && std::convertible_to<S, T>) \
        friend tensor operator SYMBOL(const tensor& a, const S& s) {                               \
            return a SYMBOL full_on(a.context(), detail::scalar_to<T>(s, "operator" #SYMBOL));     \
        }                                                                                          \
        template<class S>                                                                          \
            requires (std::is_integral_v<T> && !properties::tensor_like<S> && std::convertible_to<S, T>) \
        friend tensor operator SYMBOL(const S& s, const tensor& a) { return a SYMBOL s; }
        COGNITIVE_CL_BITWISE(&, bit_and)
        COGNITIVE_CL_BITWISE(|, bit_or)
        COGNITIVE_CL_BITWISE(^, bit_xor)
#undef COGNITIVE_CL_BITWISE

        /// Is every / any element non-zero? These wait for the device.
        bool all() const;
        bool any() const;
        mask_type all(std::ptrdiff_t dim, bool keepdim = false) const;
        mask_type any(std::ptrdiff_t dim, bool keepdim = false) const;

        /// A copy with another element type, e.g. a mask to float: `(x > 0.f).astype<float>()`.
        /// From integers only (no gradient involved).
        template<class U>
        cognitive::tensor<U, cognitive::device::kind::opencl> astype() const requires std::is_integral_v<T>;

        // ---- argmax / argmin, norms, joins, diag (tensor/opencl_ops.hpp) --
        index_type argmax() const { return arg_all(detail::cl::reduce_op::max, "argmax()"); }
        index_type argmin() const { return arg_all(detail::cl::reduce_op::min, "argmin()"); }
        index_type argmax(std::ptrdiff_t dim, bool keepdim = false) const {
            return arg_dim(dim, keepdim, detail::cl::reduce_op::max, "argmax()");
        }
        index_type argmin(std::ptrdiff_t dim, bool keepdim = false) const {
            return arg_dim(dim, keepdim, detail::cl::reduce_op::min, "argmin()");
        }

        tensor norm(double p = 2.0) const requires std::is_floating_point_v<T> {
            return norm_of(p, false, 0, false, "norm()");
        }
        tensor norm(double p, std::ptrdiff_t dim, bool keepdim = false) const requires std::is_floating_point_v<T> {
            return norm_of(p, true, dim, keepdim, "norm()");
        }
        tensor length() const requires std::is_floating_point_v<T> { return norm_of(2.0, false, 0, false, "length()"); }
        tensor length(std::ptrdiff_t dim, bool keepdim = false) const requires std::is_floating_point_v<T> {
            return norm_of(2.0, true, dim, keepdim, "length()");
        }
        tensor distance(const tensor& other, double p = 2.0) const requires std::is_floating_point_v<T> {
            return (*this - other).norm_of(p, false, 0, false, "distance()");
        }
        tensor distance(const tensor& other, double p, std::ptrdiff_t dim, bool keepdim = false) const
            requires std::is_floating_point_v<T> {
            return (*this - other).norm_of(p, true, dim, keepdim, "distance()");
        }
        /// Distance from every element to one number.
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && std::is_floating_point_v<T>)
        tensor distance(const S& s, double p = 2.0) const {
            return distance(full_on(context(), detail::scalar_to<T>(s, "distance()")), p);
        }

        /// The work behind `cat` (join along `dim`) and `stack` (along a new `dim`).
        static tensor join(std::span<const tensor> parts, std::ptrdiff_t dim, bool stacking, std::string_view where);
        tensor cat(const tensor& other, std::ptrdiff_t dim = 0) const {
            const std::array<tensor, 2> parts{*this, other};
            return join(parts, dim, false, "cat()");
        }
        tensor stack(const tensor& other, std::ptrdiff_t dim = 0) const {
            const std::array<tensor, 2> parts{*this, other};
            return join(parts, dim, true, "stack()");
        }
        tensor& cat_(const tensor& other, std::ptrdiff_t dim = 0) { return *this = cat(other, dim); }
        tensor& stack_(const tensor& other, std::ptrdiff_t dim = 0) { return *this = stack(other, dim); }

        /// numpy `diag`: 1-d gives a matrix with `v` on its `k`-th diagonal, 2-d gives that diagonal (a copy).
        static tensor diag(const tensor& v, std::ptrdiff_t k = 0);
        static tensor diag(std::initializer_list<T> values, std::ptrdiff_t k = 0) {
            return diag(from_flat({values.size()}, std::span<const T>(values.begin(), values.size())), k);
        }

        // ---- operators ----------------------------------------------------
#define COGNITIVE_CL_OPERATOR(SYMBOL, OP)                                                          \
        friend tensor operator SYMBOL(const tensor& a, const tensor& b) {                          \
            return zip(a, b, detail::cl::binary_op::OP, "operator" #SYMBOL);                       \
        }                                                                                          \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                    \
        friend tensor operator SYMBOL(const tensor& a, const S& s) {                               \
            return zip(a, full_on(a.context(), detail::scalar_to<T>(s, "operator" #SYMBOL)),       \
                       detail::cl::binary_op::OP, "operator" #SYMBOL);                             \
        }                                                                                          \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                    \
        friend tensor operator SYMBOL(const S& s, const tensor& a) {                               \
            return zip(full_on(a.context(), detail::scalar_to<T>(s, "operator" #SYMBOL)), a,       \
                       detail::cl::binary_op::OP, "operator" #SYMBOL);                             \
        }                                                                                          \
        tensor& operator SYMBOL##=(const tensor& rhs) {                                            \
            return zip_(rhs, detail::cl::binary_op::OP, "operator" #SYMBOL "=");                   \
        }                                                                                          \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                    \
        tensor& operator SYMBOL##=(const S& s) {                                                   \
            return *this SYMBOL##= full_on(context(), detail::scalar_to<T>(s, "operator" #SYMBOL "=")); \
        }

        COGNITIVE_CL_OPERATOR(+, add)
        COGNITIVE_CL_OPERATOR(-, sub)
        COGNITIVE_CL_OPERATOR(*, mul)
        COGNITIVE_CL_OPERATOR(/, div)
#undef COGNITIVE_CL_OPERATOR

        friend tensor operator-(const tensor& a) { return a.neg(); }

        // ---- reductions (queued) ------------------------------------------
        /// Integer sums wrap on overflow (the CPU tensor reports it).
        tensor sum() const { return reduce_all(detail::cl::reduce_op::sum, 1); }
        tensor sum(std::ptrdiff_t dim, bool keepdim = false) const {
            return reduce_dim(dim, keepdim, detail::cl::reduce_op::sum, false, "sum()");
        }
        /// Floating point only.
        tensor mean() const requires std::is_floating_point_v<T> {
            return reduce_all(detail::cl::reduce_op::sum, size_);
        }
        tensor mean(std::ptrdiff_t dim, bool keepdim = false) const requires std::is_floating_point_v<T> {
            return reduce_dim(dim, keepdim, detail::cl::reduce_op::sum, true, "mean()");
        }
        tensor max() const { require_elements("max()"); return reduce_all(detail::cl::reduce_op::max, 1); }
        tensor max(std::ptrdiff_t dim, bool keepdim = false) const {
            return reduce_dim(dim, keepdim, detail::cl::reduce_op::max, false, "max()");
        }
        tensor min() const { require_elements("min()"); return reduce_all(detail::cl::reduce_op::min, 1); }
        tensor min(std::ptrdiff_t dim, bool keepdim = false) const {
            return reduce_dim(dim, keepdim, detail::cl::reduce_op::min, false, "min()");
        }

        // ---- matrix product (queued) --------------------------------------
        /// Same shape rules as the CPU `matmul`.
        tensor matmul(const tensor& other) const {
            require_same_context(*this, other, "matmul()");
            const auto plan = detail::make_matmul_plan(shape(), stride(), other.shape(), other.stride(), "matmul()");
            tensor out(context(), plan.out_shape, cognitive::layout::row_major);
            if (out.size_ == 0) {
                record_matmul(out, other);
                return out;
            }
            const auto n = [](std::size_t v) { return static_cast<cl_ulong>(v); };
            detail::cl::kernel<T>(context(), "matmul").run(
                out.size_, *data_, *other.data_, *out.data_, static_cast<cl_uint>(plan.batch.size()),
                pack(plan.batch), pack(plan.a_batch_stride), pack(plan.b_batch_stride),
                n(plan.N), n(plan.K), n(plan.M),
                n(offset()), n(plan.a_row), n(plan.a_col),
                n(other.offset()), n(plan.b_row), n(plan.b_col));
            record_matmul(out, other);
            return out;
        }
        /// The backend is ignored on OpenCL.
        template<backend::selector B>
        tensor matmul(const tensor& other) const { return matmul(other); }
        /// An operand on another device is a compile error.
        template<class U, cognitive::device::kind O>
            requires (O != cognitive::device::kind::opencl)
        tensor matmul(const tensor<U, O>&) const {
            static_assert(O == cognitive::device::kind::opencl, "cognitive: operands are on different devices");
            return *this;
        }
        /// numpy `dot` for up to 2 dimensions.
        tensor dot(const tensor& other) const {
            if (ndim() == 0 || other.ndim() == 0) return *this * other;
            if (ndim() > 2 || other.ndim() > 2) {
                log::raise<log::code::dot_ndim>("dot()", shape_text(shape()), shape_text(other.shape()));
            }
            const std::size_t inner_a = shape().back();
            const std::size_t inner_b = other.shape()[0];
            if (inner_a != inner_b) {
                log::raise<log::code::dot_inner>("dot()", shape_text(shape()), shape_text(other.shape()),
                                                 inner_a, inner_b);
            }
            return matmul(other);
        }

    private:
        friend struct cognitive::autograd::access;
        template<typename, cognitive::device::kind> friend class tensor;   // results of another element type

        static mask_type compare(const tensor& a, const tensor& b, detail::cl::compare_op op, std::string_view where);
        template<class S>
        static mask_type compare_scalar(const tensor& a, const S& s, detail::cl::compare_op op, std::string_view where);
        index_type arg_all(detail::cl::reduce_op op, std::string_view where) const;
        index_type arg_dim(std::ptrdiff_t dim, bool keepdim, detail::cl::reduce_op op, std::string_view where) const;
        tensor norm_of(double p, bool by_dim, std::ptrdiff_t dim, bool keepdim, std::string_view where) const;

        // Backward rules (autograd/opencl.hpp). Each does nothing unless the operation has to be recorded.
        void record_unary(tensor& out, detail::cl::unary_op op) const;
        static void record_binary(tensor& out, const tensor& a, const tensor& b, detail::cl::binary_op op);
        void record_view(tensor& out, const geometry& target, std::string_view name) const;
        void record_copy(tensor& out) const;
        void record_matmul(tensor& out, const tensor& other) const;
        void record_clamp(tensor& out, const T* lo, const T* hi) const;
        void record_reduce(tensor& out, detail::cl::reduce_op op, std::size_t divisor) const;
        void record_reduce_dim(tensor& out, std::size_t d, bool keepdim, detail::cl::reduce_op op, bool mean) const;
        static tensor sum_to(tensor g, const shape_t& target);

        static tensor as_leaf(tensor t) {
            t.set_requires_grad(true);
            return t;
        }
        void require_not_recorded(std::string_view where) const {
            if (requires_grad() && autograd::is_grad_enabled()) log::raise<log::code::inplace_requires_grad>(where);
        }
        tensor clamp_between(const T* lo, const T* hi) const {
            tensor out(*this);
            {
                const autograd::no_grad_guard guard;
                if (lo) out = out.maximum(full_on(context(), *lo));
                if (hi) out = out.minimum(full_on(context(), *hi));
            }
            record_clamp(out, lo, hi);
            return out;
        }

        tensor(context_type ctx, shape_t shape, cognitive::layout lay)
            : geo_{std::move(shape), {}, 0},
              size_(shape::checked_numel(geo_.shape, "tensor()")),
              layout_(lay),
              data_(std::make_shared<cognitive::device::opencl::buffer<T>>(std::move(ctx), size_)) {
            geo_.stride = contiguous_stride(geo_.shape, lay);
        }

        tensor(std::shared_ptr<cognitive::device::opencl::buffer<T>> data, geometry geo, cognitive::layout lay,
               bool read_only)
            : geo_(std::move(geo)),
              size_(shape::checked_numel(geo_.shape, "tensor()")),
              layout_(lay),
              read_only_(read_only),
              data_(std::move(data)) {}

        static cl_ulong8 pack(const shape_t& values) { return detail::cl::pack(values, "tensor<opencl>"); }

        static tensor full_on(const context_type& ctx, const T& value) {
            tensor out(ctx, shape_t{}, cognitive::layout::row_major);
            out.fill(value);
            return out;
        }

        void require_storage(std::string_view where) const {
            if (!data_) log::raise<log::code::no_storage>(where);
        }
        void require_elements(std::string_view where) const {
            if (size_ == 0) log::raise<log::code::reduce_empty>(where, shape_text(geo_.shape));
        }
        /// Writable, and no element is shared by two work-items.
        void require_in_place(std::string_view where) const {
            require_storage(where);
            if (read_only_) log::raise<log::code::read_only_write>(where);
            require_not_recorded(where);
            for (std::size_t d = 0; d < ndim(); ++d) {
                if (geo_.shape[d] > 1 && geo_.stride[d] == 0) {
                    log::raise<log::code::opencl_usage>(where, "cannot compute in place through a broadcast view");
                }
            }
        }
        static void require_same_context(const tensor& a, const tensor& b, std::string_view where) {
            if (a.context() != b.context()) log::raise<log::code::device_mismatch>(where);
        }

        T element(std::size_t position) const {
            require_storage("at()");
            return data_->read(position, 1)[0];
        }

        template<class... Idx>
        auto index_with(bool read_only, const Idx&... idx) const {
            if constexpr ((detail::integer_index<Idx> && ...)) {
                const std::array<std::ptrdiff_t, sizeof...(Idx)> at{static_cast<std::ptrdiff_t>(idx)...};
                shape::require_index_count(at.size(), geo_.shape, "operator()");
                std::size_t position = geo_.offset;
                for (std::size_t d = 0; d < at.size(); ++d) {
                    position += shape::normalize_index(at[d], geo_.shape[d], d, "operator()") * geo_.stride[d];
                }
                return element(position);
            } else {
                const std::array<shape::index_spec, sizeof...(Idx)> specs{detail::to_spec(idx)...};
                return derive([&](const geometry& g) { return shape::index_view(g, specs, "operator()"); },
                              read_only, "Index");
            }
        }

        template<class Fn>
        tensor derive(const Fn& fn, bool read_only, std::string_view name) const {
            require_storage("view()");
            geometry g = fn(geo_);
            const std::size_t end = extent_end(g);
            if (end > data_->size()) {
                log::raise<log::code::view_out_of_storage>("view()", shape_text(g.shape), shape_text(g.stride),
                                                           g.offset, end, data_->size());
            }
            tensor out(data_, std::move(g), layout_, read_only);
            if constexpr (autograd::differentiable<T>) {
                if (autograd::needs_graph(*this)) {
                    // The same view of a packed tensor of this shape: where backward puts the gradient.
                    const geometry packed{geo_.shape, contiguous_stride(geo_.shape, cognitive::layout::row_major), 0};
                    record_view(out, fn(packed), name);
                }
            }
            return out;
        }

        /// Queues `out = op(a)`; `a` broadcasts to the shape of `out`.
        static void run_unary(const tensor& a, tensor& out, detail::cl::unary_op op) {
            if (out.size_ == 0) return;
            const shape_t a_stride = shape::broadcast_stride(a.shape(), a.stride(), out.shape(), "tensor<opencl>");
            detail::cl::kernel<T>(out.context(), "unary", static_cast<int>(op)).run(
                out.size_, *a.data_, *out.data_, static_cast<cl_uint>(out.ndim()), pack(out.shape()),
                pack(a_stride), static_cast<cl_ulong>(a.offset()),
                pack(out.stride()), static_cast<cl_ulong>(out.offset()));
        }
        /// Queues `out = op(a, b)`; `a` and `b` broadcast to the shape of `out`.
        static void run_binary(const tensor& a, const tensor& b, tensor& out, detail::cl::binary_op op,
                               std::string_view where) {
            const shape_t a_stride = shape::broadcast_stride(a.shape(), a.stride(), out.shape(), where);
            const shape_t b_stride = shape::broadcast_stride(b.shape(), b.stride(), out.shape(), where);
            if (out.size_ == 0) return;
            detail::cl::kernel<T>(out.context(), "binary", static_cast<int>(op)).run(
                out.size_, *a.data_, *b.data_, *out.data_, static_cast<cl_uint>(out.ndim()), pack(out.shape()),
                pack(a_stride), static_cast<cl_ulong>(a.offset()),
                pack(b_stride), static_cast<cl_ulong>(b.offset()),
                pack(out.stride()), static_cast<cl_ulong>(out.offset()));
        }

        tensor map(detail::cl::unary_op op) const {
            tensor out(context(), geo_.shape, cognitive::layout::row_major);
            run_unary(*this, out, op);
            record_unary(out, op);
            return out;
        }
        tensor& map_(detail::cl::unary_op op, std::string_view where) {
            require_in_place(where);
            data_->mark_modified();
            run_unary(*this, *this, op);
            return *this;
        }
        static tensor zip(const tensor& a, const tensor& b, detail::cl::binary_op op, std::string_view where) {
            require_same_context(a, b, where);
            tensor out(a.context(), shape::broadcast_shapes(a.shape(), b.shape(), where),
                       cognitive::layout::row_major);
            run_binary(a, b, out, op, where);
            record_binary(out, a, b, op);
            return out;
        }
        tensor& zip_(const tensor& rhs, detail::cl::binary_op op, std::string_view where) {
            require_in_place(where);
            require_same_context(*this, rhs, where);
            if (rhs.requires_grad() && autograd::is_grad_enabled()) {
                log::raise<log::code::inplace_requires_grad>(where);
            }
            // The work-items run in any order: a right side over the same memory is read from a copy.
            const tensor source = shares_storage_with(rhs) && !(geo_ == rhs.geo_) ? rhs.copy() : rhs;
            data_->mark_modified();
            run_binary(*this, source, *this, op, where);
            return *this;
        }

        tensor reduce_all(detail::cl::reduce_op op, std::size_t divisor) const {
            tensor out(context(), shape_t{}, cognitive::layout::row_major);
            if (size_ == 0) {
                // Only sum and mean get here: 0, or 0 / 0 for a mean.
                out.fill(divisor == 0 ? std::numeric_limits<T>::quiet_NaN() : T{});
                record_reduce(out, op, divisor);
                return out;
            }
            const std::size_t groups = std::min<std::size_t>(size_, 256);
            tensor part(context(), shape_t{groups}, cognitive::layout::row_major);
            detail::cl::kernel<T>(context(), "reduce_chunks", static_cast<int>(op)).run(
                groups, *data_, *part.data_, static_cast<cl_uint>(ndim()), pack(geo_.shape), pack(geo_.stride),
                static_cast<cl_ulong>(geo_.offset), static_cast<cl_ulong>(size_));
            detail::cl::kernel<T>(context(), "reduce_lanes", static_cast<int>(op)).run(
                1, *part.data_, *out.data_, cl_uint{0}, pack({}), pack({}), cl_ulong{0},
                static_cast<cl_ulong>(groups), cl_ulong{1}, static_cast<cl_ulong>(divisor));
            record_reduce(out, op, divisor);
            return out;
        }

        tensor reduce_dim(std::ptrdiff_t dim, bool keepdim, detail::cl::reduce_op op, bool mean,
                          std::string_view where) const {
            const std::size_t d = shape::normalize_dim(dim, ndim(), where);
            const std::size_t extent = geo_.shape[d];
            if (extent == 0 && op != detail::cl::reduce_op::sum) {
                log::raise<log::code::reduce_empty>(where, shape_text(geo_.shape));
            }
            shape_t kept_shape = geo_.shape, kept_stride = geo_.stride, out_shape = geo_.shape;
            kept_shape.erase(kept_shape.begin() + static_cast<std::ptrdiff_t>(d));
            kept_stride.erase(kept_stride.begin() + static_cast<std::ptrdiff_t>(d));
            out_shape[d] = 1;

            tensor out(context(), std::move(out_shape), cognitive::layout::row_major);
            if (mean && extent == 0) {
                out.fill(std::numeric_limits<T>::quiet_NaN());
            } else if (out.size_ > 0) {
                detail::cl::kernel<T>(context(), "reduce_lanes", static_cast<int>(op)).run(
                    out.size_, *data_, *out.data_, static_cast<cl_uint>(kept_shape.size()), pack(kept_shape),
                    pack(kept_stride), static_cast<cl_ulong>(geo_.offset), static_cast<cl_ulong>(extent),
                    static_cast<cl_ulong>(geo_.stride[d]), static_cast<cl_ulong>(mean ? extent : 1));
            }
            tensor result = keepdim ? out : out.squeeze(static_cast<std::ptrdiff_t>(d));
            record_reduce_dim(result, d, keepdim, op, mean);
            return result;
        }

        geometry geo_;
        std::size_t size_ = 1;
        cognitive::layout layout_ = cognitive::layout::row_major;
        bool read_only_ = false;
        std::shared_ptr<cognitive::device::opencl::buffer<T>> data_;
        std::shared_ptr<autograd::node<T, cognitive::device::kind::opencl>> grad_fn_;
    };
}

// Comparisons, argmax, norms, joins, diag.
#include <cognitive/tensor/opencl_ops.hpp>
// `std::cout << tensor`.
#include <cognitive/io/print_opencl.hpp>
// Backward rules: they use the operations of the class above.
#include <cognitive/autograd/opencl.hpp>
// Free functions, so that this one include gives the whole OpenCL tensor.
#include <cognitive/ops/opencl.hpp>
#endif
