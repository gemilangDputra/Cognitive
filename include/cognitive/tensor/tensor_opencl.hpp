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
 *  - `to<device::kind::cpu>()` / `to<device::kind::opencl>()` move between the two tensor types.
 *  - `t(i, j) = v` queues a write of one element (slow in a loop: use `from_host` for many values).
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
 *  - `astype<U>()` converts between all element types.
 *  - Comparisons, argmax, norms, `cat` / `stack` and `diag` are in tensor/opencl_ops.hpp.
 *  - Linear algebra (`solve`, `inv`, `det`, `qr`, `lu`, `cholesky`, `svd`, `eigh`, ...) is in
 *    tensor/opencl_linalg.hpp.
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
#include <cognitive/tensor/random.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/geometry/matmul_plan.hpp>
#include <cognitive/geometry/reshape.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/geometry/views.hpp>

#include <algorithm>
#include <array>
#include <complex>
#include <cmath>
#include <cstdlib>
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

        // Computed on the device: nothing is built on the host or copied.
        static tensor eye(std::size_t n) { return eye(n, n); }
        static tensor eye(std::size_t n, std::size_t m, std::ptrdiff_t k = 0,
                          cognitive::layout lay = cognitive::layout::row_major) {
            tensor out = zeros({n, m}, lay);
            tensor line = out.diagonal(k);
            line.fill(T{1});
            return out;
        }
        static tensor arange(T stop) { return arange(T{0}, stop, T{1}); }
        static tensor arange(T start, T stop, T step = T{1}) {
            if (step == T{0}) log::raise<log::code::arange_step_zero>("arange()");
            const long double a = static_cast<long double>(start), s = static_cast<long double>(step);
            const long double count_f = std::ceil((static_cast<long double>(stop) - a) / s);
            const std::size_t count = count_f > 0 ? static_cast<std::size_t>(count_f) : 0;
            tensor out = empty({count});
            if (count == 0) return out;
            if constexpr (std::is_floating_point_v<T>) {
                out.run_range(start, a, s, static_cast<cl_ulong>(count));   // no element is replaced by `stop`
            } else {
                detail::cl::kernel<T>(out.context(), "range_int").run(
                    count, *out.data_, static_cast<cl_ulong>(start), static_cast<cl_ulong>(step));
            }
            return out;
        }
        static tensor linspace(T start, T stop, std::size_t num, bool endpoint = true) {
            if constexpr (std::is_floating_point_v<T>) {
                tensor out = empty({num});
                if (num == 0) return out;
                const long double a = static_cast<long double>(start);
                const std::size_t gaps = endpoint ? num - 1 : num;
                const long double step = gaps == 0 ? 0.0L : (static_cast<long double>(stop) - a)
                                                                / static_cast<long double>(gaps);
                out.run_range(stop, a, step, static_cast<cl_ulong>(endpoint && num > 1 ? num - 1 : num));
                return out;
            } else {
                // Integers are cut from a fractional position in long double, which a device does not have.
                return from_host(host_type::linspace(start, stop, num, endpoint));
            }
        }
        // Random values come from a counter-based generator on the device. `cognitive::random::seed` makes
        // them reproducible; they are not the same numbers as those of the CPU tensor.
        static tensor rand(shape_t shape) requires properties::fractional_number<T> {
            return rand(std::move(shape), T{0}, T{1});
        }
        static tensor randn(shape_t shape) requires properties::fractional_number<T> {
            return randn(std::move(shape), T{0}, T{1});
        }
        static tensor rand(shape_t shape, T low, T high) requires properties::fractional_number<T> {
            if (!(low < high)) {
                log::raise<log::code::range_empty>("rand()", static_cast<long double>(low), static_cast<long double>(high));
            }
            tensor out = empty(std::move(shape));
            if (out.size_ > 0) {
                constexpr std::size_t per = std::is_same_v<T, double> ? 2 : 4;   // PER in tensor.cl
                detail::cl::kernel<T>(out.context(), "random_uniform").run(
                    (out.size_ + per - 1) / per, *out.data_, next_key(), low, high, static_cast<cl_ulong>(out.size_));
            }
            return out;
        }
        static tensor randn(shape_t shape, T mean, T stddev) requires properties::fractional_number<T> {
            if (stddev < T{0} || !(stddev == stddev)) {
                log::raise<log::code::stddev_negative>("randn()", static_cast<long double>(stddev));
            }
            tensor out = empty(std::move(shape));
            if (out.size_ > 0) {
                constexpr std::size_t per = std::is_same_v<T, double> ? 2 : 4;   // PER in tensor.cl
                detail::cl::kernel<T>(out.context(), "random_normal").run(
                    (out.size_ + per - 1) / per, *out.data_, next_key(), mean, stddev, static_cast<cl_ulong>(out.size_));
            }
            return out;
        }
        static tensor randint(T low, T high, shape_t shape) requires properties::whole_number<T> {
            if (!(low < high)) {
                log::raise<log::code::range_empty>("randint()", static_cast<long double>(low),
                                                   static_cast<long double>(high));
            }
            tensor out = empty(std::move(shape));
            const cl_ulong first = static_cast<cl_ulong>(low);
            const cl_ulong span = static_cast<cl_ulong>(high) - first;
            if (out.size_ > 0) {
                detail::cl::kernel<T>(out.context(), "random_int").run(out.size_, *out.data_, next_key(), first, span);
            }
            return out;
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
        static tensor rand(shape_t shape, T low, T high, autograd::requires_grad_t)
            requires properties::fractional_number<T> {
            return as_leaf(rand(std::move(shape), low, high));
        }
        static tensor randn(shape_t shape, T mean, T stddev, autograd::requires_grad_t)
            requires properties::fractional_number<T> {
            return as_leaf(randn(std::move(shape), mean, stddev));
        }
        static tensor randint(T low, T high, shape_t shape, autograd::requires_grad_t)
            requires properties::whole_number<T> {
            return as_leaf(randint(low, high, std::move(shape)));   // integers: reports grad_needs_float
        }
        static tensor empty_like(const tensor& other, autograd::requires_grad_t) { return as_leaf(empty_like(other)); }
        static tensor zeros_like(const tensor& other, autograd::requires_grad_t) { return as_leaf(zeros_like(other)); }
        static tensor ones_like(const tensor& other, autograd::requires_grad_t) { return as_leaf(ones_like(other)); }
        static tensor full_like(const tensor& other, const T& value, autograd::requires_grad_t) {
            return as_leaf(full_like(other, value));
        }
        static tensor eye(std::size_t n, autograd::requires_grad_t) { return as_leaf(eye(n)); }
        static tensor eye(std::size_t n, std::size_t m, autograd::requires_grad_t) { return as_leaf(eye(n, m)); }
        static tensor eye(std::size_t n, std::size_t m, std::ptrdiff_t k, autograd::requires_grad_t,
                          cognitive::layout lay = cognitive::layout::row_major) {
            return as_leaf(eye(n, m, k, lay));
        }
        static tensor arange(T stop, autograd::requires_grad_t) { return as_leaf(arange(stop)); }
        static tensor arange(T start, T stop, autograd::requires_grad_t) { return as_leaf(arange(start, stop)); }
        static tensor arange(T start, T stop, T step, autograd::requires_grad_t) {
            return as_leaf(arange(start, stop, step));
        }
        static tensor linspace(T start, T stop, std::size_t num, autograd::requires_grad_t) {
            return as_leaf(linspace(start, stop, num));
        }
        static tensor linspace(T start, T stop, std::size_t num, bool endpoint, autograd::requires_grad_t) {
            return as_leaf(linspace(start, stop, num, endpoint));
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

        /// The tensor on device `D`: `to<device::kind::cpu>()` copies to the host (and waits); `opencl` is
        /// this handle. A gradient does not cross devices, so a tensor that requires grad is refused in
        /// grad mode: use `detach().to<D>()`.
        template<cognitive::device::kind D>
        cognitive::tensor<T, D> to() const {
            if constexpr (D == cognitive::device::kind::opencl) {
                return *this;
            } else {
                static_assert(D == cognitive::device::kind::cpu, "cognitive: this device is not implemented");
                if (requires_grad() && autograd::is_grad_enabled()) {
                    log::raise<log::code::opencl_usage>("to()", "gradients cannot cross devices; use detach().to<D>()");
                }
                return to_host();
            }
        }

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
        /// One element, returned by `t(i, j)`. Reading waits for the device; `t(i, j) = v` only queues the
        /// write. `auto x = t(0, 1);` keeps the reference: write `T x = t(0, 1);` for the value.
        class element_ref {
        public:
            element_ref(const element_ref&) = default;
            T get() const { return buffer_->read(position_, 1)[0]; }
            operator T() const { return get(); }   // NOLINT: implicit on purpose
            element_ref& operator=(const T& value) {
                if (read_only_) log::raise<log::code::read_only_write>("operator()");
                if (tracked_ && autograd::is_grad_enabled()) log::raise<log::code::inplace_requires_grad>("operator()");
                buffer_->mark_modified();
                buffer_->fill(position_, 1, value);
                return *this;
            }
            element_ref& operator=(const element_ref& other) { return *this = other.get(); }
            friend std::ostream& operator<<(std::ostream& os, const element_ref& ref) { return os << +ref.get(); }

        private:
            friend class tensor;
            element_ref(std::shared_ptr<cognitive::device::opencl::buffer<T>> buffer, std::size_t position,
                        bool read_only, bool tracked)
                : buffer_(std::move(buffer)), position_(position), read_only_(read_only), tracked_(tracked) {}

            std::shared_ptr<cognitive::device::opencl::buffer<T>> buffer_;
            std::size_t position_;
            bool read_only_;
            bool tracked_;
        };

        /// `t(i, j)`: an `element_ref` (non-const) or the value (const). With a slice: a view.
        template<class... Idx>
            requires (sizeof...(Idx) > 0 && (detail::index_like<Idx> && ...))
        auto operator()(const Idx&... idx) {
            if constexpr ((detail::integer_index<Idx> && ...)) {
                require_storage("operator()");
                for (std::size_t d = 0; d < ndim(); ++d) {
                    if (geo_.shape[d] > 1 && geo_.stride[d] == 0) {
                        log::warn<log::code::broadcast_write>("operator()", d, geo_.shape[d]);
                        break;
                    }
                }
                return element_ref(data_, index_position(idx...), read_only_, requires_grad());
            } else {
                return index_with(read_only_, idx...);
            }
        }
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

        // ---- in-place views: this handle becomes the view ----------------
        tensor& transpose_(std::ptrdiff_t d0, std::ptrdiff_t d1) { return *this = transpose(d0, d1); }
        tensor& permute_(std::span<const std::ptrdiff_t> dims) { return *this = permute(dims); }
        tensor& permute_(std::initializer_list<std::ptrdiff_t> dims) { return *this = permute(dims); }
        tensor& slice_(std::ptrdiff_t dim, const cognitive::slice& range) { return *this = slice(dim, range); }
        tensor& slice_(std::ptrdiff_t dim, std::size_t begin, std::size_t end) { return *this = slice(dim, begin, end); }
        tensor& select_(std::ptrdiff_t dim, std::ptrdiff_t index) { return *this = select(dim, index); }
        tensor& unsqueeze_(std::ptrdiff_t dim) { return *this = unsqueeze(dim); }
        tensor& squeeze_() { return *this = squeeze(); }
        tensor& squeeze_(std::ptrdiff_t dim) { return *this = squeeze(dim); }
        tensor& expand_(const shape_t& target) { return *this = expand(target); }
        tensor& broadcast_to_(const shape_t& target) { return *this = expand(target); }
        tensor& reshape_(std::span<const std::ptrdiff_t> spec) { return *this = reshape(spec); }
        tensor& reshape_(std::initializer_list<std::ptrdiff_t> spec) { return *this = reshape(spec); }
        tensor& flatten_(std::ptrdiff_t start = 0, std::ptrdiff_t end = -1) { return *this = flatten(start, end); }
        tensor& diagonal_(std::ptrdiff_t k = 0) { return *this = diagonal(k); }
        tensor& as_const_() { return *this = as_const(); }
        tensor& detach_() { return *this = detach(); }

        // ---- writing and copying (queued) --------------------------------
        void fill(const T& value) {
            require_storage("fill()");
            if (read_only_) log::raise<log::code::read_only_write>("fill()");
            require_not_recorded("fill()");
            if (size_ == 0) return;
            data_->mark_modified();
            if (detail::cl::row_packed(geo_.shape, geo_.stride)) {
                data_->fill(geo_.offset, size_, value);
                return;
            }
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
        COGNITIVE_CL_UNARY(erf, erf, std::is_floating_point_v<T>)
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

        // ---- in-place maximum / minimum / clamp --------------------------
        tensor& maximum_(const tensor& other) { return zip_(other, detail::cl::binary_op::maximum, "maximum_()"); }
        tensor& minimum_(const tensor& other) { return zip_(other, detail::cl::binary_op::minimum, "minimum_()"); }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)
        tensor& maximum_(const S& s) {
            return zip_scalar_(detail::scalar_to<T>(s, "maximum_()"), detail::cl::binary_op::maximum, "maximum_()");
        }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)
        tensor& minimum_(const S& s) {
            return zip_scalar_(detail::scalar_to<T>(s, "minimum_()"), detail::cl::binary_op::minimum, "minimum_()");
        }
        tensor& clamp_min_(const T& lo) { return zip_scalar_(lo, detail::cl::binary_op::maximum, "clamp_min_()"); }
        tensor& clamp_max_(const T& hi) { return zip_scalar_(hi, detail::cl::binary_op::minimum, "clamp_max_()"); }
        tensor& clamp_(const T& lo, const T& hi) {
            if (hi < lo) log::raise<log::code::opencl_usage>("clamp_()", "the lower bound is above the upper bound");
            clamp_min_(lo);
            return clamp_max_(hi);
        }

        // ---- maximum / minimum / pow with a number -----------------------
#define COGNITIVE_CL_SCALAR_MEMBER(NAME, CONSTRAINT)                                               \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && CONSTRAINT)      \
        tensor NAME(const S& s) const {                                                            \
            return zip_scalar(*this, detail::scalar_to<T>(s, #NAME "()"), false, detail::cl::binary_op::NAME); \
        }
        COGNITIVE_CL_SCALAR_MEMBER(maximum, std::is_arithmetic_v<T>)
        COGNITIVE_CL_SCALAR_MEMBER(minimum, std::is_arithmetic_v<T>)
        COGNITIVE_CL_SCALAR_MEMBER(pow, std::is_floating_point_v<T>)
#undef COGNITIVE_CL_SCALAR_MEMBER
        /// `maximum(s, t)`, `minimum(s, t)`, `pow(s, t)`: the number is the first operand.
        static tensor scalar_first_maximum(const T& s, const tensor& a) {
            return zip_scalar(a, s, true, detail::cl::binary_op::maximum);
        }
        static tensor scalar_first_minimum(const T& s, const tensor& a) {
            return zip_scalar(a, s, true, detail::cl::binary_op::minimum);
        }
        static tensor scalar_first_pow(const T& s, const tensor& a) requires std::is_floating_point_v<T> {
            return zip_scalar(a, s, true, detail::cl::binary_op::pow);
        }
        tensor& pow_(const tensor& exponent) requires std::is_floating_point_v<T> {
            return zip_(exponent, detail::cl::binary_op::pow, "pow_()");
        }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && std::is_floating_point_v<T>)
        tensor& pow_(const S& s) {
            return zip_scalar_(detail::scalar_to<T>(s, "pow_()"), detail::cl::binary_op::pow, "pow_()");
        }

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
            return compare_value(a, static_cast<T>(static_cast<bool>(s)), detail::cl::compare_op::OP); \
        }                                                                                          \
        template<class S> requires std::is_arithmetic_v<S>                                         \
        friend mask_type operator SYMBOL(const S& s, const tensor& a) { return a SYMBOL s; }
        COGNITIVE_CL_LOGIC(&&, logical_and)
        COGNITIVE_CL_LOGIC(||, logical_or)
#undef COGNITIVE_CL_LOGIC
        friend mask_type operator!(const tensor& a) {
            return compare_value(a, T{}, detail::cl::compare_op::equal);
        }

        // `&` `|` `^`: integers (and masks), keep the element type.
#define COGNITIVE_CL_BITWISE(SYMBOL, OP)                                                           \
        friend tensor operator SYMBOL(const tensor& a, const tensor& b) requires std::is_integral_v<T> { \
            return zip(a, b, detail::cl::binary_op::OP, "operator" #SYMBOL);                       \
        }                                                                                          \
        template<class S>                                                                          \
            requires (std::is_integral_v<T> && !properties::tensor_like<S> && std::convertible_to<S, T>) \
        friend tensor operator SYMBOL(const tensor& a, const S& s) {                               \
            return zip_scalar(a, detail::scalar_to<T>(s, "operator" #SYMBOL), false, detail::cl::binary_op::OP); \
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

        /// A copy with another element type (integers, float, double), in device memory:
        /// `(x > 0.f).astype<float>()`, `x.astype<std::int32_t>()`.
        ///  - floating -> integer truncates toward zero and saturates at the limits of `U`; NaN gives 0.
        ///  - integer -> narrower integer wraps.
        ///  - `U == T` is `copy()`, so the gradient flows. Gradients do not cross element types: a tensor
        ///    that requires grad is refused (in grad mode); use `detach().astype<U>()`.
        template<class U>
        cognitive::tensor<U, cognitive::device::kind::opencl> astype() const;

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
        // Many tensors at once: `*this` first, then `others`, in that order.
        tensor cat(std::span<const tensor> others, std::ptrdiff_t dim = 0) const {
            return join(with_self(others), dim, false, "cat()");
        }
        tensor cat(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0) const {
            return cat(std::span<const tensor>(others.begin(), others.size()), dim);
        }
        tensor stack(std::span<const tensor> others, std::ptrdiff_t dim = 0) const {
            return join(with_self(others), dim, true, "stack()");
        }
        tensor stack(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0) const {
            return stack(std::span<const tensor>(others.begin(), others.size()), dim);
        }
        tensor& cat_(const tensor& other, std::ptrdiff_t dim = 0) { return *this = cat(other, dim); }
        tensor& cat_(std::span<const tensor> others, std::ptrdiff_t dim = 0) { return *this = cat(others, dim); }
        tensor& cat_(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0) { return *this = cat(others, dim); }
        tensor& stack_(const tensor& other, std::ptrdiff_t dim = 0) { return *this = stack(other, dim); }
        tensor& stack_(std::span<const tensor> others, std::ptrdiff_t dim = 0) { return *this = stack(others, dim); }
        tensor& stack_(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0) { return *this = stack(others, dim); }

        /// numpy `diag`: 1-d gives a matrix with `v` on its `k`-th diagonal, 2-d gives that diagonal (a copy).
        static tensor diag(const tensor& v, std::ptrdiff_t k = 0);
        static tensor diag(std::initializer_list<T> values, std::ptrdiff_t k = 0) {
            return diag(from_flat({values.size()}, std::span<const T>(values.begin(), values.size())), k);
        }
        static tensor diag(std::initializer_list<T> values, std::ptrdiff_t k, autograd::requires_grad_t) {
            return as_leaf(diag(values, k));
        }

        // ---- operators ----------------------------------------------------
#define COGNITIVE_CL_OPERATOR(SYMBOL, OP)                                                          \
        friend tensor operator SYMBOL(const tensor& a, const tensor& b) {                          \
            return zip(a, b, detail::cl::binary_op::OP, "operator" #SYMBOL);                       \
        }                                                                                          \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                    \
        friend tensor operator SYMBOL(const tensor& a, const S& s) {                               \
            return zip_scalar(a, detail::scalar_to<T>(s, "operator" #SYMBOL), false, detail::cl::binary_op::OP); \
        }                                                                                          \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                    \
        friend tensor operator SYMBOL(const S& s, const tensor& a) {                               \
            return zip_scalar(a, detail::scalar_to<T>(s, "operator" #SYMBOL), true, detail::cl::binary_op::OP); \
        }                                                                                          \
        tensor& operator SYMBOL##=(const tensor& rhs) {                                            \
            return zip_(rhs, detail::cl::binary_op::OP, "operator" #SYMBOL "=");                   \
        }                                                                                          \
        template<class S>                                                                          \
            requires (!properties::tensor_like<S> && std::convertible_to<S, T>)                    \
        tensor& operator SYMBOL##=(const S& s) {                                                   \
            return zip_scalar_(detail::scalar_to<T>(s, "operator" #SYMBOL "="), detail::cl::binary_op::OP, \
                               "operator" #SYMBOL "=");                                            \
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
            if (run_matmul_tiled(other, plan, out)) {
                record_matmul(out, other);
                return out;
            }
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

        // ---- linear algebra (tensor/opencl_linalg.hpp) ---------------------
        /// The functions of the CPU tensor on the last two dimensions; float and double.
        tensor solve(const tensor& b) const requires std::is_floating_point_v<T>;
        tensor inv() const requires std::is_floating_point_v<T>;
        tensor det() const requires std::is_floating_point_v<T>;
        tensor trace() const;
        index_type rank() const requires std::is_floating_point_v<T>;
        index_type rank(const T& tolerance) const requires std::is_floating_point_v<T>;
        tensor cond() const requires std::is_floating_point_v<T>;
        tensor cholesky() const requires std::is_floating_point_v<T>;
        cognitive::qr_result<T, cognitive::device::kind::opencl> qr() const requires std::is_floating_point_v<T>;
        cognitive::lu_result<T, cognitive::device::kind::opencl> lu() const requires std::is_floating_point_v<T>;
        cognitive::svd_result<T, cognitive::device::kind::opencl> svd() const requires std::is_floating_point_v<T>;
        cognitive::eigh_result<T, cognitive::device::kind::opencl> eigh() const requires std::is_floating_point_v<T>;
        tensor eigvalsh() const requires std::is_floating_point_v<T>;
        /// Complex results have no OpenCL type: `values` / `vectors` are host tensors.
        cognitive::eig_result<T> eig() const requires std::is_floating_point_v<T>;
        cognitive::tensor<std::complex<T>> eigvals() const requires std::is_floating_point_v<T>;
        cognitive::schur_result<T, cognitive::device::kind::opencl> schur() const requires std::is_floating_point_v<T>;
        cognitive::lstsq_result<T, cognitive::device::kind::opencl> lstsq(const tensor& b) const
            requires std::is_floating_point_v<T>;

    private:
        friend struct cognitive::autograd::access;
        template<typename, cognitive::device::kind> friend class tensor;   // results of another element type

        static mask_type compare(const tensor& a, const tensor& b, detail::cl::compare_op op, std::string_view where);
        static mask_type compare_value(const tensor& a, const T& s, detail::cl::compare_op op);
        template<class S>
        static mask_type compare_scalar(const tensor& a, const S& s, detail::cl::compare_op op, std::string_view where);
        index_type arg_all(detail::cl::reduce_op op, std::string_view where) const;
        index_type arg_dim(std::ptrdiff_t dim, bool keepdim, detail::cl::reduce_op op, std::string_view where) const;
        tensor norm_of(double p, bool by_dim, std::ptrdiff_t dim, bool keepdim, std::string_view where) const;

        // Backward rules (autograd/opencl.hpp). Each does nothing unless the operation has to be recorded.
        void record_unary(tensor& out, detail::cl::unary_op op) const;
        static void record_scalar(tensor& out, const tensor& a, const T& s, bool reversed, detail::cl::binary_op op);
        static void record_binary(tensor& out, const tensor& a, const tensor& b, detail::cl::binary_op op);
        void record_view(tensor& out, const geometry& target, std::string_view name) const;
        void record_copy(tensor& out) const;
        void record_matmul(tensor& out, const tensor& other) const;
        void record_clamp(tensor& out, const T* lo, const T* hi) const;
        void record_reduce(tensor& out, detail::cl::reduce_op op, std::size_t divisor) const;
        void record_reduce_dim(tensor& out, std::size_t d, bool keepdim, detail::cl::reduce_op op, bool mean) const;
        static tensor sum_to(tensor g, const shape_t& target);

        std::vector<tensor> with_self(std::span<const tensor> others) const {
            std::vector<tensor> parts;
            parts.reserve(others.size() + 1);
            parts.push_back(*this);
            parts.insert(parts.end(), others.begin(), others.end());
            return parts;
        }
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
                if (lo) out = zip_scalar(out, *lo, false, detail::cl::binary_op::maximum);
                if (hi) out = zip_scalar(out, *hi, false, detail::cl::binary_op::minimum);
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
        std::size_t index_position(const Idx&... idx) const {
            const std::array<std::ptrdiff_t, sizeof...(Idx)> at{static_cast<std::ptrdiff_t>(idx)...};
            shape::require_index_count(at.size(), geo_.shape, "operator()");
            std::size_t position = geo_.offset;
            for (std::size_t d = 0; d < at.size(); ++d) {
                position += shape::normalize_index(at[d], geo_.shape[d], d, "operator()") * geo_.stride[d];
            }
            return position;
        }

        template<class... Idx>
        auto index_with(bool read_only, const Idx&... idx) const {
            if constexpr ((detail::integer_index<Idx> && ...)) {
                return element(index_position(idx...));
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
            if (detail::cl::same_packing(out.shape(), a_stride, out.stride())) {
                detail::cl::kernel<T>(out.context(), "unary_flat", static_cast<int>(op)).run(
                    out.size_, *a.data_, *out.data_, static_cast<cl_ulong>(a.offset()),
                    static_cast<cl_ulong>(out.offset()));
                return;
            }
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
            if (detail::cl::same_packing(out.shape(), a_stride, out.stride())
                && detail::cl::same_packing(out.shape(), b_stride, out.stride())) {
                detail::cl::kernel<T>(out.context(), "binary_flat", static_cast<int>(op)).run(
                    out.size_, *a.data_, *b.data_, *out.data_, static_cast<cl_ulong>(a.offset()),
                    static_cast<cl_ulong>(b.offset()), static_cast<cl_ulong>(out.offset()));
                return;
            }
            detail::cl::kernel<T>(out.context(), "binary", static_cast<int>(op)).run(
                out.size_, *a.data_, *b.data_, *out.data_, static_cast<cl_uint>(out.ndim()), pack(out.shape()),
                pack(a_stride), static_cast<cl_ulong>(a.offset()),
                pack(b_stride), static_cast<cl_ulong>(b.offset()),
                pack(out.stride()), static_cast<cl_ulong>(out.offset()));
        }

        public:
        // ---- for kernels of other modules ----------------------------------
        /// Uninitialised tensor on the given context.
        static tensor empty_on(const context_type& ctx, shape_t shape,
                               cognitive::layout lay = cognitive::layout::row_major) {
            return tensor(ctx, std::move(shape), lay);
        }
        /// Row-major tensor on the given context holding `values`.
        static tensor from_flat_on(const context_type& ctx, shape_t shape, const std::vector<T>& values) {
            tensor out(ctx, std::move(shape), cognitive::layout::row_major);
            if (values.size() != out.size_) {
                log::raise<log::code::opencl_usage>("from_flat_on()", "the values do not match the shape");
            }
            if (out.size_ != 0) out.data_->write(values);
            return out;
        }
        /// Row-major copy at offset 0, outside the autograd graph: what a kernel can index directly.
        tensor packed() const {
            tensor out(context(), geo_.shape, cognitive::layout::row_major);
            run_unary(*this, out, detail::cl::unary_op::identity);
            return out;
        }
        /// The buffer behind this tensor, for kernels. The elements start at `offset()`.
        const cognitive::device::opencl::buffer<T>& cl_buffer() const {
            require_storage("cl_buffer()");
            return *data_;
        }
        private:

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

        /// Queues `out = op(a, s)`, or `op(s, a)` when `reversed`; `a` broadcasts to the shape of `out`.
        static void run_scalar(const tensor& a, const T& s, bool reversed, tensor& out, detail::cl::binary_op op) {
            if (out.size_ == 0) return;
            const shape_t a_stride = shape::broadcast_stride(a.shape(), a.stride(), out.shape(), "tensor<opencl>");
            const cl_uint flip = reversed ? 1 : 0;
            if (detail::cl::same_packing(out.shape(), a_stride, out.stride())) {
                detail::cl::kernel<T>(out.context(), "binary_scalar_flat", static_cast<int>(op)).run(
                    out.size_, *a.data_, s, flip, *out.data_, static_cast<cl_ulong>(a.offset()),
                    static_cast<cl_ulong>(out.offset()));
                return;
            }
            detail::cl::kernel<T>(out.context(), "binary_scalar", static_cast<int>(op)).run(
                out.size_, *a.data_, s, flip, *out.data_, static_cast<cl_uint>(out.ndim()), pack(out.shape()),
                pack(a_stride), static_cast<cl_ulong>(a.offset()), pack(out.stride()),
                static_cast<cl_ulong>(out.offset()));
        }
        static tensor zip_scalar(const tensor& a, const T& s, bool reversed, detail::cl::binary_op op) {
            tensor out(a.context(), a.shape(), cognitive::layout::row_major);
            run_scalar(a, s, reversed, out, op);
            record_scalar(out, a, s, reversed, op);
            return out;
        }
        tensor& zip_scalar_(const T& s, detail::cl::binary_op op, std::string_view where) {
            require_in_place(where);
            data_->mark_modified();
            run_scalar(*this, s, false, *this, op);
            return *this;
        }

        /// Runs the tiled kernel on a GPU / accelerator (or with COGNITIVE_OPENCL_MATMUL=tiled) when the
        /// matrices are large enough and the device allows the work-group; the
        /// largest of 16 x 16, 8 x 8, 4 x 4 that fits. Small products use the simple kernel.
        bool run_matmul_tiled(const tensor& other, const detail::matmul_plan& plan, tensor& out) const {
            if (plan.M < 4 || plan.N < 4 || plan.K < 4 || out.size_ < (std::size_t{1} << 14) / plan.K) return false;
            // A CPU device has caches and no separate local memory: tiling only adds copies there.
            const char* forced = std::getenv("COGNITIVE_OPENCL_MATMUL");
            if (detail::cl::is_cpu_device(*context()) && !(forced && std::string_view(forced) == "tiled")) return false;
            const auto n = [](std::size_t v) { return static_cast<cl_ulong>(v); };
            for (std::size_t side : {16, 8, 4}) {
                if (2 * side * side * sizeof(T) > context()->device().local_memory) continue;
                auto& task = detail::cl::kernel<T>(context(), "matmul_tiled", 0, " -DTS=" + std::to_string(side));
                if (task.max_group_size() < side * side) continue;
                const auto up = [side](std::size_t v) { return (v + side - 1) / side * side; };
                const cognitive::device::opencl::local_memory tile{side * side * sizeof(T)};
                task.run_groups(
                    {up(plan.N), up(plan.M), out.size_ / (plan.M * plan.N)}, {side, side, 1},
                    *data_, *other.data_, *out.data_, static_cast<cl_uint>(plan.batch.size()),
                    pack(plan.batch), pack(plan.a_batch_stride), pack(plan.b_batch_stride),
                    n(plan.N), n(plan.K), n(plan.M),
                    n(offset()), n(plan.a_row), n(plan.a_col),
                    n(other.offset()), n(plan.b_row), n(plan.b_col), tile, tile);
                return true;
            }
            return false;
        }

        static cl_ulong next_key() {
            const std::lock_guard<std::mutex> lock(cognitive::random::engine_mutex());
            return static_cast<cl_ulong>(cognitive::random::engine()());
        }
        /// `out[i] = start + i * step`, except element `last`, which is `stop`.
        void run_range(const T& stop, long double start, long double step, cl_ulong last) {
            const auto& extensions = context()->device().extensions;
            if (std::is_same_v<T, double> || extensions.find("cl_khr_fp64") != std::string::npos) {
                const std::string wide = std::is_same_v<T, double> ? " -DWIDE=double"
                                                                   : " -DWIDE=double -DCOGNITIVE_WIDE_FP64";
                detail::cl::kernel<T>(context(), "range", 0, wide).run(
                    size_, *data_, static_cast<double>(start), static_cast<double>(step), last, stop);
            } else {
                detail::cl::kernel<T>(context(), "range").run(
                    size_, *data_, static_cast<T>(start), static_cast<T>(step), last, stop);
            }
        }

        tensor reduce_all(detail::cl::reduce_op op, std::size_t divisor) const {
            tensor out(context(), shape_t{}, cognitive::layout::row_major);
            if (size_ == 0) {
                // Only sum and mean get here: 0, or 0 / 0 for a mean.
                out.fill(divisor == 0 ? std::numeric_limits<T>::quiet_NaN() : T{});
                record_reduce(out, op, divisor);
                return out;
            }
            // Level 1 splits the elements over the whole device, later levels shrink the parts until one
            // work-item can finish them.
            std::size_t width = std::min(size_, detail::cl::reduction_width(*context()));
            tensor part(context(), shape_t{width}, cognitive::layout::row_major);
            const char* first = detail::cl::is_cpu_device(*context()) ? "reduce_chunks" : "reduce_strided";
            detail::cl::kernel<T>(context(), first, static_cast<int>(op)).run(
                width, *data_, *part.data_, static_cast<cl_uint>(ndim()), pack(geo_.shape), pack(geo_.stride),
                static_cast<cl_ulong>(geo_.offset), static_cast<cl_ulong>(size_));
            while (width > 256) {
                const std::size_t next = (width + 31) / 32;
                tensor smaller(context(), shape_t{next}, cognitive::layout::row_major);
                detail::cl::kernel<T>(context(), "reduce_chunks", static_cast<int>(op)).run(
                    next, *part.data_, *smaller.data_, cl_uint{1}, pack(part.shape()), pack(part.stride()),
                    cl_ulong{0}, static_cast<cl_ulong>(width));
                part = std::move(smaller);
                width = next;
            }
            detail::cl::kernel<T>(context(), "reduce_lanes", static_cast<int>(op)).run(
                1, *part.data_, *out.data_, cl_uint{0}, pack({}), pack({}), cl_ulong{0},
                static_cast<cl_ulong>(width), cl_ulong{1}, static_cast<cl_ulong>(divisor));
            record_reduce(out, op, divisor);
            return out;
        }

        /// Work-items per lane: 1 unless there are too few lanes to keep the device busy.
        std::size_t lane_chunks(std::size_t lanes, std::size_t extent) const {
            if (lanes == 0 || extent < 64) return 1;
            return std::max<std::size_t>(1, std::min(detail::cl::reduction_width(*context()) / lanes, extent / 32));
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
            } else if (const std::size_t chunks = lane_chunks(out.size_, extent); chunks > 1) {
                // Few long lanes: each one is split over several work-items.
                tensor part(context(), shape_t{out.size_ * chunks}, cognitive::layout::row_major);
                detail::cl::kernel<T>(context(), "reduce_lane_chunks", static_cast<int>(op)).run(
                    part.size_, *data_, *part.data_, static_cast<cl_uint>(kept_shape.size()), pack(kept_shape),
                    pack(kept_stride), static_cast<cl_ulong>(geo_.offset), static_cast<cl_ulong>(extent),
                    static_cast<cl_ulong>(geo_.stride[d]), static_cast<cl_ulong>(chunks));
                detail::cl::kernel<T>(context(), "reduce_lanes", static_cast<int>(op)).run(
                    out.size_, *part.data_, *out.data_, cl_uint{1}, pack({out.size_}), pack({chunks}), cl_ulong{0},
                    static_cast<cl_ulong>(chunks), cl_ulong{1}, static_cast<cl_ulong>(mean ? extent : 1));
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
// solve, qr, lu, svd, ...
#include <cognitive/tensor/opencl_linalg.hpp>
#endif
