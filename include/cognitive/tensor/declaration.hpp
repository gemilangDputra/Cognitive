#pragma once

#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

#include <cognitive/autograd/requires_grad.hpp>
#include <cognitive/backend/algorithms.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/tensor/definition.hpp>
#include <cognitive/geometry/geometry.hpp>
#include <cognitive/tensor/scalar.hpp>
#include <cognitive/geometry/layout.hpp>
#include <cognitive/geometry/slice.hpp>
#include <cognitive/tensor/nested_list.hpp>
#include <cognitive/device/cpu/storage.hpp>
#include <cognitive/device/kind.hpp>
#include <cognitive/properties/is_can_arithmetic.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/tensor/element_ref.hpp>
#include <cognitive/tensor/indexing.hpp>

/**
 * @file declaration.hpp
 * @brief The `tensor<T>` class: its interface and data members (no definitions).
 *
 * Every definition header includes THIS file, never `tensor.hpp`, so each one
 * compiles on its own and the include graph has no cycle. `tensor.hpp` is the
 * public header: this declaration plus all the definitions below.
 *
 *   constructors.hpp      construction, copy, move
 *   factories.hpp         zeros, ones, full, empty, eye, from_flat, *_like
 *   range_factories.hpp   arange, linspace
 *   random_factories.hpp  rand, randn, randint
 *   access.hpp            locks, at, item, fill, operator()
 *   views.hpp             view, transpose, permute, slice, select, ...
 *   reshape.hpp           reshape, flatten
 *   copy.hpp              copy, detach
 *   autograd_api.hpp      requires_grad, grad, backward
 *   diag.hpp              diag, diagonal, eye with a diagonal offset
 *   join.hpp              cat, stack (and cat_, stack_)
 *   inplace_views.hpp     transpose_, permute_, slice_, ... (the handle becomes the view)
 *   (ops/)                matmul, reductions, operators, element-wise math, in-place math
 */

namespace cognitive {
    namespace detail {
        struct join_access;
        struct inplace_access;
    }
    namespace autograd {
        struct access;
    }

    /**
     * @brief An n-dimensional array: geometry plus a shared, lock-protected storage.
     *
     * A tensor is a *handle*. Copying it (like `view()` and every other view
     * function) makes another handle on the same storage and the same graph
     * node, and copies no elements; `copy()` is the deep copy. A view *is* a
     * tensor, there is no separate view type.
     *
     * Const views: view functions called on a `const` tensor return a *const
     * view* (`is_read_only()`), which can be read but never written.
     *
     * Element type: any default-constructible type. Operations exist exactly
     * when `T` supports them (duck typing); gradients need a `T` that keeps fractions (`properties::fractional_number`).
     *
     * Thread-safety: elements are protected by the storage's reader/writer
     * lock; the handle itself behaves like a `std::vector` (concurrent `const`
     * use is fine, mutating it needs external synchronisation).
     */
    template<typename T>
    class tensor<T, device::kind::cpu> {
    public:
        using value_type = T;

        /// Name used by the pretty printer.
        static constexpr std::string_view type_name = "tensor";

        // ---- construction (constructors.hpp) ---------------------------
        // Nested braces, ranks 1 to 4, like np.array. Values must already be
        // of type T. `tensor<T>({{x}})` is ambiguous (rank 1 or 2): use
        // `tensor<T>({x})` or `from_flat`.
        tensor(detail::nested_list_t<T, 1> values, layout lay = layout::row_major);
        tensor(detail::nested_list_t<T, 2> values, layout lay = layout::row_major);
        tensor(detail::nested_list_t<T, 3> values, layout lay = layout::row_major);
        tensor(detail::nested_list_t<T, 4> values, layout lay = layout::row_major);

        // The same, and the tensor starts tracking gradients.
        tensor(detail::nested_list_t<T, 1> values, autograd::requires_grad_t, layout lay = layout::row_major);
        tensor(detail::nested_list_t<T, 2> values, autograd::requires_grad_t, layout lay = layout::row_major);
        tensor(detail::nested_list_t<T, 3> values, autograd::requires_grad_t, layout lay = layout::row_major);
        tensor(detail::nested_list_t<T, 4> values, autograd::requires_grad_t, layout lay = layout::row_major);

        /// Another handle on the same storage and graph node (no elements copied).
        tensor(const tensor& other);
        tensor(tensor&& other) noexcept;
        tensor& operator=(const tensor& other);
        tensor& operator=(tensor&& other) noexcept;
        ~tensor() = default;

        // ---- factories (factories.hpp) ---------------------------------
        /// Uninitialised elements, like np.empty (non-trivial types are default-constructed).
        static tensor empty(shape_t shape, layout lay = layout::row_major);
        static tensor empty(shape_t shape, autograd::requires_grad_t, layout lay = layout::row_major);
        static tensor full(shape_t shape, const T& value, layout lay = layout::row_major);
        static tensor full(shape_t shape, const T& value, autograd::requires_grad_t, layout lay = layout::row_major);
        static tensor zeros(shape_t shape, layout lay = layout::row_major);
        static tensor zeros(shape_t shape, autograd::requires_grad_t, layout lay = layout::row_major);
        static tensor ones(shape_t shape, layout lay = layout::row_major);
        static tensor ones(shape_t shape, autograd::requires_grad_t, layout lay = layout::row_major);
        /// Same shape and layout as `other`, new storage.
        static tensor empty_like(const tensor& other);
        static tensor zeros_like(const tensor& other);
        static tensor ones_like(const tensor& other);
        static tensor full_like(const tensor& other, const T& value);
        /// The `*_like` factories as gradient-tracking leaves.
        static tensor empty_like(const tensor& other, autograd::requires_grad_t);
        static tensor zeros_like(const tensor& other, autograd::requires_grad_t);
        static tensor ones_like(const tensor& other, autograd::requires_grad_t);
        static tensor full_like(const tensor& other, const T& value, autograd::requires_grad_t);
        /// `n x m` matrix with ones on the diagonal (`m` defaults to `n`).
        static tensor eye(std::size_t n, std::size_t m = static_cast<std::size_t>(-1))
            requires requires { T{1}; T{}; };
        static tensor eye(std::size_t n, autograd::requires_grad_t)
            requires requires { T{1}; T{}; };
        static tensor eye(std::size_t n, std::size_t m, autograd::requires_grad_t)
            requires requires { T{1}; T{}; };
        /// `n x m` matrix with ones on the `k`-th diagonal (`k > 0` above the main one, `k < 0` below).
        static tensor eye(std::size_t n, std::size_t m, std::ptrdiff_t k,
                          cognitive::layout lay = cognitive::layout::row_major)
            requires requires { T{1}; T{}; };
        static tensor eye(std::size_t n, std::size_t m, std::ptrdiff_t k, autograd::requires_grad_t,
                          cognitive::layout lay = cognitive::layout::row_major)
            requires requires { T{1}; T{}; };
        /// Square matrix with `values` on its `k`-th diagonal (size `n + |k|`), zeros elsewhere.
        static tensor diag(std::initializer_list<T> values, std::ptrdiff_t k = 0);
        static tensor diag(std::initializer_list<T> values, std::ptrdiff_t k, autograd::requires_grad_t);
        /// numpy `diag`: a 1-d `v` becomes a matrix with `v` on its `k`-th diagonal, a 2-d `v` gives
        /// a copy of its `k`-th diagonal as a vector. Gradients flow through both.
        static tensor diag(const tensor& v, std::ptrdiff_t k = 0);
        /// Any rank from flat values in logical (row-major) order.
        static tensor from_flat(shape_t shape, std::span<const T> values, layout lay = layout::row_major);
        static tensor from_flat(shape_t shape, std::span<const T> values, autograd::requires_grad_t,
                                layout lay = layout::row_major);

        // ---- numeric factories (range_factories.hpp, random_factories.hpp)
        static tensor arange(T stop) requires properties::number_like<T>;
        static tensor arange(T start, T stop, T step = T{1}) requires properties::number_like<T>;
        static tensor linspace(T start, T stop, std::size_t num, bool endpoint = true)
            requires properties::number_like<T>;
        static tensor arange(T stop, autograd::requires_grad_t) requires properties::number_like<T>;
        static tensor arange(T start, T stop, autograd::requires_grad_t) requires properties::number_like<T>;
        static tensor arange(T start, T stop, T step, autograd::requires_grad_t)
            requires properties::number_like<T>;
        static tensor linspace(T start, T stop, std::size_t num, autograd::requires_grad_t)
            requires properties::number_like<T>;
        static tensor linspace(T start, T stop, std::size_t num, bool endpoint, autograd::requires_grad_t)
            requires properties::number_like<T>;
        /// Uniform in `[0, 1)` / `[low, high)`.
        static tensor rand(shape_t shape) requires properties::fractional_number<T>;
        static tensor rand(shape_t shape, T low, T high) requires properties::fractional_number<T>;
        /// Normal distribution (mean 0, stddev 1 by default).
        static tensor randn(shape_t shape) requires properties::fractional_number<T>;
        static tensor randn(shape_t shape, T mean, T stddev) requires properties::fractional_number<T>;
        /// Uniform integers in `[low, high)`.
        static tensor randint(T low, T high, shape_t shape)
            requires properties::whole_number<T>;
        /// The random factories as gradient-tracking leaves (`randint` yields an
        /// integer tensor, so it reports the usual "only floating point" error).
        static tensor rand(shape_t shape, autograd::requires_grad_t) requires properties::fractional_number<T>;
        static tensor rand(shape_t shape, T low, T high, autograd::requires_grad_t)
            requires properties::fractional_number<T>;
        static tensor randn(shape_t shape, autograd::requires_grad_t) requires properties::fractional_number<T>;
        static tensor randn(shape_t shape, T mean, T stddev, autograd::requires_grad_t)
            requires properties::fractional_number<T>;
        static tensor randint(T low, T high, shape_t shape, autograd::requires_grad_t)
            requires properties::whole_number<T>;

        // ---- metadata ----------------------------------------------------
        /// Extent of every dimension. Empty for a 0-d (scalar) tensor.
        const shape_t& shape() const noexcept { return geo_.shape; }
        /// Distance in elements between neighbours along each dimension.
        const shape_t& stride() const noexcept { return geo_.stride; }
        /// Total number of elements.
        std::size_t size() const noexcept { return size_; }
        std::size_t ndim() const noexcept { return geo_.shape.size(); }
        /// Index of the first element inside the shared storage.
        std::size_t offset() const noexcept { return geo_.offset; }
        /// Layout the allocation was created with (strides are the truth).
        cognitive::layout layout() const noexcept { return layout_; }
        /// True for const views: readable, never writable.
        bool is_read_only() const noexcept { return read_only_; }
        /// Identity of the shared storage (for comparisons only).
        const void* storage_id() const noexcept { return data_.get(); }
        /// Counts the write accesses to the storage this handle (and every view of it) uses; 0 without storage.
        /// Autograd compares it to catch in-place changes to tensors a backward pass still needs.
        std::uint64_t version() const noexcept { return data_ ? data_->version() : 0; }
        bool shares_storage_with(const tensor& other) const noexcept {
            return data_ && data_ == other.data_;
        }

        // ---- device (access.hpp) ---------------------------------------
        /// Where the elements live. Always `cpu` for now.
        cognitive::device::kind device() const noexcept { return cognitive::device::kind::cpu; }
        /// The tensor on `target`. For `cpu` this is the same handle (shared storage, nothing
        /// is copied); `opencl` and `cuda` are not implemented yet and raise.
        tensor to(cognitive::device::kind target) const;
        /// The same chosen at compile time, which can change the type: `to<device::kind::opencl>()` copies
        /// to the device (include tensor/tensor_opencl.hpp). A gradient does not cross devices.
        template<cognitive::device::kind D>
        cognitive::tensor<T, D> to() const;

        // ---- element access (access.hpp) -------------------------------
        /// Shared access to the whole storage (element `(i, j)` is at
        /// `data()[offset() + i*stride()[0] + j*stride()[1]]`). Keep it short-lived.
        device::cpu::read_access<T> request_read() const;
        /// Exclusive access; fails for a const view.
        device::cpu::write_access<T> request_write();
        /// One element by non-negative indices (takes the read lock).
        T at(std::initializer_list<std::size_t> indices) const;
        /// The only element of a one-element tensor.
        T item() const;
        /// Sets every element (exclusive lock).
        void fill(const T& value);

        /// `t(i, j, ...)` element or `t(slice{}, i, ...)` view; indices may be
        /// negative. All integers: an `element_ref` (non-const) or the value
        /// (const). Any slice: a view (integers drop their dimension).
        template<class... Idx>
            requires (sizeof...(Idx) > 0 && (detail::index_like<Idx> && ...))
        auto operator()(const Idx&... idx);
        template<class... Idx>
            requires (sizeof...(Idx) > 0 && (detail::index_like<Idx> && ...))
        auto operator()(const Idx&... idx) const;

        // ---- views (views.hpp): share storage, copy nothing ------------
        // Called on a const tensor they return a const view.
        tensor view();
        tensor view() const;
        /// Same elements, never writable through the result.
        tensor as_const() const;
        /// Dimensions swapped; negative dimensions allowed.
        tensor transpose(std::ptrdiff_t dim0, std::ptrdiff_t dim1);
        tensor transpose(std::ptrdiff_t dim0, std::ptrdiff_t dim1) const;
        /// Dimensions reordered: result dimension i is input dimension dims[i].
        tensor permute(std::span<const std::ptrdiff_t> dims);
        tensor permute(std::span<const std::ptrdiff_t> dims) const;
        tensor permute(std::initializer_list<std::ptrdiff_t> dims);
        tensor permute(std::initializer_list<std::ptrdiff_t> dims) const;
        /// numpy-style `start:stop:step` along `dim` (clamped).
        tensor slice(std::ptrdiff_t dim, const cognitive::slice& range);
        tensor slice(std::ptrdiff_t dim, const cognitive::slice& range) const;
        /// Strict `[begin, end)` along `dim`: out of range is an error.
        tensor slice(std::ptrdiff_t dim, std::size_t begin, std::size_t end);
        tensor slice(std::ptrdiff_t dim, std::size_t begin, std::size_t end) const;
        /// Index `index` along `dim`; that dimension disappears.
        tensor select(std::ptrdiff_t dim, std::ptrdiff_t index);
        tensor select(std::ptrdiff_t dim, std::ptrdiff_t index) const;
        /// A new dimension of size 1 at `dim`.
        tensor unsqueeze(std::ptrdiff_t dim);
        tensor unsqueeze(std::ptrdiff_t dim) const;
        /// Drops every dimension of size 1 / dimension `dim` if it has size 1.
        tensor squeeze();
        tensor squeeze() const;
        tensor squeeze(std::ptrdiff_t dim);
        tensor squeeze(std::ptrdiff_t dim) const;
        /// The `k`-th diagonal of a 2-d tensor as a 1-d view (writable like any other view).
        tensor diagonal(std::ptrdiff_t k = 0);
        tensor diagonal(std::ptrdiff_t k = 0) const;
        /// Seen with another shape by broadcasting (stride 0, no memory).
        tensor expand(const shape_t& target);
        tensor expand(const shape_t& target) const;
        tensor broadcast_to(const shape_t& target) { return expand(target); }
        tensor broadcast_to(const shape_t& target) const { return expand(target); }

        // ---- reshape (reshape.hpp): views only, never copy -------------
        /// New shape (one `-1` allowed). Fails when the strides do not allow
        /// a view; use `copy().reshape(...)` then.
        tensor reshape(std::span<const std::ptrdiff_t> shape);
        tensor reshape(std::span<const std::ptrdiff_t> shape) const;
        tensor reshape(std::initializer_list<std::ptrdiff_t> shape);
        tensor reshape(std::initializer_list<std::ptrdiff_t> shape) const;
        /// Dimensions `start_dim..end_dim` merged into one.
        tensor flatten(std::ptrdiff_t start_dim = 0, std::ptrdiff_t end_dim = -1);
        tensor flatten(std::ptrdiff_t start_dim = 0, std::ptrdiff_t end_dim = -1) const;

        // ---- copies (copy.hpp) -----------------------------------------
        /// Deep copy: new storage, writable. Gradients flow through it.
        tensor copy() const;
        /// Same elements, cut from the graph (no gradient tracking).
        tensor detach() const;

        // ---- joins (join.hpp): new tensor, new storage, autograd-aware ---
        // `a.cat(b, dim)` is `cat({a, b}, dim)`: `*this` first, then `others`, in that order.
        // Every one is also a free function (`cognitive::cat(list, dim)`), and the in-place form
        // (`cat_`, `stack_`) is at the end of the class.
        /// Joins along the existing dimension `dim`; the shapes may differ only there. Negative `dim` allowed.
        tensor cat(const tensor& other, std::ptrdiff_t dim = 0) const;
        tensor cat(std::span<const tensor> others, std::ptrdiff_t dim = 0) const;
        tensor cat(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0) const;
        /// Joins along a new dimension inserted at `dim` (`0..ndim`, negative counts from the end); the shapes must be equal.
        tensor stack(const tensor& other, std::ptrdiff_t dim = 0) const;
        tensor stack(std::span<const tensor> others, std::ptrdiff_t dim = 0) const;
        tensor stack(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0) const;

        // ---- autograd (autograd_api.hpp) -------------------------------
        /// True if this tensor takes part in gradient tracking.
        bool requires_grad() const noexcept { return grad_fn_ != nullptr; }
        /// True for tensors made by the user (also those without gradients).
        bool is_leaf() const noexcept;
        /// Starts or stops tracking gradients of a leaf. Only this handle changes.
        void set_requires_grad(bool enable);
        /// Accumulated gradient of a leaf as a const view; empty if none yet.
        std::optional<tensor> grad() const;
        /// Forgets the accumulated gradient (no-op if there is none).
        void zero_grad();
        /// Name of the operation that made this tensor ("Mul", ...), "" for leaves.
        std::string_view grad_fn_name() const noexcept;
        /// Back-propagates from this single-element tensor (seed 1).
        void backward(bool retain_graph = false) requires properties::fractional_number<T>;
        /// Back-propagates `grad` (same shape as this tensor).
        void backward(const tensor& grad, bool retain_graph = false) requires properties::fractional_number<T>;

        // ---- operations that need T to support them (ops/) ---------------
        /// Matrix product (needs `T + T` and `T * T`); see ops/matmul.hpp.
        tensor matmul(const tensor& other) const
            requires (properties::can_add<T> && properties::can_mul<T>);
        /// The same on a named backend: `a.matmul<backend::blas>(b)` (strict, see backend/tags.hpp).
        template<backend::selector B>
        tensor matmul(const tensor& other) const
            requires (properties::can_add<T> && properties::can_mul<T>);
        /// Sum of all elements (0-d result); the zero is `T{}`.
        tensor sum() const requires properties::can_add<T>;
        /// Sum along `dim`.
        tensor sum(std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_add<T>;
        /// Mean of all elements (0-d) / along `dim`: `sum / count` in `T`
        /// (an integer `T` divides as integers do).
        tensor mean() const requires properties::can_mean<T>;
        tensor mean(std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_mean<T>;
        /// Largest / smallest element (0-d) / along `dim` (needs only `T < T`).
        /// Empty input is an error. Gradient: the full reduction splits it
        /// evenly between ties, the `dim` form gives it to the first one.
        tensor max() const requires properties::can_less<T>;
        tensor max(std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_less<T>;
        tensor min() const requires properties::can_less<T>;
        tensor min(std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_less<T>;
        /// Index of the largest / smallest element: into the flattened row-major order (0-d), or along
        /// `dim`. The first of equal elements wins (like `max`); an empty input is an error. No gradient.
        tensor<std::int64_t> argmax() const requires properties::can_less<T>;
        tensor<std::int64_t> argmax(std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_less<T>;
        tensor<std::int64_t> argmin() const requires properties::can_less<T>;
        tensor<std::int64_t> argmin(std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_less<T>;
        /// p-norm over everything (0-d) or along `dim`: `p = 2` Euclidean, `1` sum of |x|, `+-inf` largest /
        /// smallest |x|, `0` count of nonzeros, any other `p` is `(sum |x|^p)^(1/p)` (ops/norm.hpp).
        /// The gradient at a zero norm is 0.
        tensor norm(double p = 2.0) const requires properties::can_float_math<T>;
        tensor norm(double p, std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_float_math<T>;
        /// Euclidean length: `norm(2)`.
        tensor length() const requires properties::can_float_math<T>;
        tensor length(std::ptrdiff_t dim, bool keepdim = false) const requires properties::can_float_math<T>;
        /// Linear algebra on the last two dimensions (any leading dimensions are a batch); ops/linalg.hpp.
        /// `a.solve(b)` is `x` with `a x = b` (`b` is `n x k`, or a vector for a 2-d `a`); `inv`, `det` and the
        /// reduced `svd` (`u`, `s`, `vh`) follow. `solve`, `inv` and `det` carry gradients, `svd` does not.
        /// Backends: LAPACK, Eigen, native (`cognitive::solve<backend::lapack>(a, b)`).
        tensor solve(const tensor& b) const requires properties::can_float_math<T>;
        tensor inv() const requires properties::can_float_math<T>;
        tensor det() const requires properties::can_float_math<T>;
        svd_result<T> svd() const requires properties::can_float_math<T>;
        /// Factorisations (ops/factorizations.hpp): `l`, `{q, r}`, `{p, l, u}`.
        tensor cholesky() const requires properties::can_float_math<T>;
        qr_result<T> qr() const requires properties::can_float_math<T>;
        lu_result<T> lu() const requires properties::can_float_math<T>;
        /// Eigenvalue problems and the real Schur form (ops/eigenvalues.hpp).
        eig_result<T> eig() const requires std::floating_point<T>;
        tensor<std::complex<T>> eigvals() const requires std::floating_point<T>;
        eigh_result<T> eigh() const requires properties::can_float_math<T>;
        tensor eigvalsh() const requires properties::can_float_math<T>;
        schur_result<T> schur() const requires properties::can_float_math<T>;
        /// Matrix properties (ops/matrix_properties.hpp) and least squares (ops/lstsq.hpp).
        tensor trace() const requires properties::can_add<T>;
        tensor<std::int64_t> rank() const requires properties::can_float_math<T>;
        tensor<std::int64_t> rank(const T& tolerance) const requires properties::can_float_math<T>;
        tensor cond() const requires properties::can_float_math<T>;
        lstsq_result<T> lstsq(const tensor& b) const requires properties::can_float_math<T>;
        /// `norm(*this - other, p)` (broadcast).
        tensor distance(const tensor& other, double p = 2.0) const requires properties::can_float_math<T>;
        tensor distance(const tensor& other, double p, std::ptrdiff_t dim, bool keepdim = false) const
            requires properties::can_float_math<T>;
        /// Inner product, numpy `dot` for up to 2 dimensions: 1-d . 1-d is a
        /// 0-d tensor, 2-d operands multiply as matrices, a 0-d operand scales.
        tensor dot(const tensor& other) const
            requires (properties::can_add<T> && properties::can_mul<T>);
        /// True when every element is truthy (true for an empty tensor).
        bool all() const requires properties::truthy<T>;
        /// True when at least one element is truthy (false for an empty tensor).
        bool any() const requires properties::truthy<T>;
        /// The same along `dim` (a `tensor<bool>`).
        tensor<bool> all(std::ptrdiff_t dim, bool keepdim = false) const requires properties::truthy<T>;
        tensor<bool> any(std::ptrdiff_t dim, bool keepdim = false) const requires properties::truthy<T>;

        // ---- in-place arithmetic (ops/inplace.hpp) -------------------------
        // The right side is broadcast to this tensor's shape (it must not
        // grow it); writing to a tensor that requires grad is reported as a
        // warning, like `fill`. Scalars are converted to `T` only when the value survives (tensor/scalar.hpp).
        tensor& operator+=(const tensor& rhs) requires properties::can_add<T>;
        tensor& operator-=(const tensor& rhs) requires properties::can_sub<T>;
        tensor& operator*=(const tensor& rhs) requires properties::can_mul<T>;
        tensor& operator/=(const tensor& rhs) requires properties::can_div<T>;
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_add<T>)
        tensor& operator+=(const S& s) { return *this += full({}, detail::scalar_to<T>(s, "operator+=")); }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_sub<T>)
        tensor& operator-=(const S& s) { return *this -= full({}, detail::scalar_to<T>(s, "operator-=")); }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_mul<T>)
        tensor& operator*=(const S& s) { return *this *= full({}, detail::scalar_to<T>(s, "operator*=")); }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_div<T>)
        tensor& operator/=(const S& s) { return *this /= full({}, detail::scalar_to<T>(s, "operator/=")); }

        // ---- in-place manipulation (tensor/inplace_views.hpp) -------------
        // Like PyTorch's trailing underscore: the handle itself becomes the view
        // (`t.transpose_(0, 1)` is `t = t.transpose(0, 1)`). No element moves, the
        // storage and the graph are shared as with the out-of-place form.
        tensor& transpose_(std::ptrdiff_t dim0, std::ptrdiff_t dim1);
        tensor& permute_(std::span<const std::ptrdiff_t> dims);
        tensor& permute_(std::initializer_list<std::ptrdiff_t> dims);
        tensor& slice_(std::ptrdiff_t dim, const cognitive::slice& range);
        tensor& slice_(std::ptrdiff_t dim, std::size_t begin, std::size_t end);
        tensor& select_(std::ptrdiff_t dim, std::ptrdiff_t index);
        tensor& unsqueeze_(std::ptrdiff_t dim);
        tensor& squeeze_();
        tensor& squeeze_(std::ptrdiff_t dim);
        tensor& expand_(const shape_t& target);
        tensor& reshape_(std::span<const std::ptrdiff_t> shape);
        tensor& reshape_(std::initializer_list<std::ptrdiff_t> shape);
        tensor& flatten_(std::ptrdiff_t start_dim = 0, std::ptrdiff_t end_dim = -1);
        tensor& diagonal_(std::ptrdiff_t k = 0);
        tensor& broadcast_to_(const shape_t& target);
        /// The handle becomes read-only (`t = t.as_const()`).
        tensor& as_const_();
        /// The handle is cut from the graph (`t = t.detach()`): it keeps the storage and loses its gradient tracking.
        tensor& detach_();

        // Joins are not views: the result has new storage, and the handle is replaced by it
        // (`t.cat_(u, 0)` is `t = t.cat(u, 0)`). Other handles on the old storage are unaffected.
        tensor& cat_(const tensor& other, std::ptrdiff_t dim = 0);
        tensor& cat_(std::span<const tensor> others, std::ptrdiff_t dim = 0);
        tensor& cat_(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0);
        tensor& stack_(const tensor& other, std::ptrdiff_t dim = 0);
        tensor& stack_(std::span<const tensor> others, std::ptrdiff_t dim = 0);
        tensor& stack_(std::initializer_list<tensor> others, std::ptrdiff_t dim = 0);

        // ---- element-wise math (ops/unary_math.hpp, pairwise.hpp, clamp.hpp) ----
        // New tensor, autograd-aware. Every one is also a free function (`cognitive::abs(t)`),
        // and the ones with a backend can name it: `abs<backend::onednn>(t)`. The natural log is `ln(t)` as a free function.
        /// `|x|`. Needs `T{}`, `x < 0` and `-x`.
        tensor abs() const requires properties::can_abs<T>;
        /// -1, 0 or +1 (NaN stays NaN). Gradient is zero.
        tensor sign() const requires properties::can_sign<T>;
        /// `x * x`.
        tensor square() const requires properties::can_square<T>;
        /// sqrt, exp, log (natural), and rounding: floor, ceil, trunc, round (half to even).
        tensor sqrt() const requires properties::can_float_math<T>;
        tensor exp() const requires properties::can_float_math<T>;
        tensor log() const requires properties::can_float_math<T>;
        tensor floor() const requires properties::can_float_math<T>;
        tensor ceil() const requires properties::can_float_math<T>;
        tensor trunc() const requires properties::can_float_math<T>;
        tensor round() const requires properties::can_float_math<T>;
        /// Trigonometric, hyperbolic and their inverses (ops/trig.hpp). Radians; asin / acos / atanh are NaN
        /// outside their domain. The gradient is the usual derivative.
        tensor sin() const requires properties::can_float_math<T>;
        tensor cos() const requires properties::can_float_math<T>;
        tensor tan() const requires properties::can_float_math<T>;
        tensor asin() const requires properties::can_float_math<T>;
        tensor acos() const requires properties::can_float_math<T>;
        tensor atan() const requires properties::can_float_math<T>;
        tensor sinh() const requires properties::can_float_math<T>;
        tensor cosh() const requires properties::can_float_math<T>;
        tensor tanh() const requires properties::can_float_math<T>;
        tensor asinh() const requires properties::can_float_math<T>;
        tensor acosh() const requires properties::can_float_math<T>;
        tensor atanh() const requires properties::can_float_math<T>;
        /// cbrt, rsqrt (`1 / sqrt(x)`), reciprocal (`1 / x`), log2, log10, exp2
        /// (ops/unary_extra.hpp).
        tensor cbrt() const requires properties::can_float_math<T>;
        tensor rsqrt() const requires properties::can_float_math<T>;
        tensor reciprocal() const requires properties::can_float_math<T>;
        tensor log2() const requires properties::can_float_math<T>;
        tensor log10() const requires properties::can_float_math<T>;
        tensor exp2() const requires properties::can_float_math<T>;
        /// `min(max(x, lo), hi)`; the gradient is 1 where `lo <= x <= hi`, else 0.
        tensor clamp(const T& lo, const T& hi) const requires properties::can_order<T>;
        tensor clamp_min(const T& lo) const requires properties::can_order<T>;
        tensor clamp_max(const T& hi) const requires properties::can_order<T>;
        /// Element-wise larger / smaller of two tensors (broadcast). NaN propagates.
        tensor maximum(const tensor& other) const requires properties::can_order<T>;
        tensor minimum(const tensor& other) const requires properties::can_order<T>;
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
        tensor maximum(const S& s) const { return maximum(full({}, detail::scalar_to<T>(s, "maximum()"))); }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
        tensor minimum(const S& s) const { return minimum(full({}, detail::scalar_to<T>(s, "minimum()"))); }
        /// `x ^ e` element-wise (broadcast), `e` a tensor or a number; gradient flows to both. Eigen
        /// accelerates float / double: `cognitive::pow<backend::eigen>(x, e)` (ops/power.hpp).
        tensor pow(const tensor& exponent) const requires properties::can_float_math<T>;
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_float_math<T>)
        tensor pow(const S& exponent) const { return pow(full({}, detail::scalar_to<T>(exponent, "pow()"))); }

        // ---- in-place element-wise math (ops/inplace_math.hpp) -------------
        // Write through every handle on the storage (like `+=`): a tensor that requires
        // grad is reported as a warning, a const view is an error.
        tensor& neg_() requires properties::can_neg<T>;
        tensor& abs_() requires properties::can_abs<T>;
        tensor& sign_() requires properties::can_sign<T>;
        tensor& square_() requires properties::can_square<T>;
        tensor& sqrt_() requires properties::can_float_math<T>;
        tensor& exp_() requires properties::can_float_math<T>;
        tensor& log_() requires properties::can_float_math<T>;
        tensor& floor_() requires properties::can_float_math<T>;
        tensor& ceil_() requires properties::can_float_math<T>;
        tensor& trunc_() requires properties::can_float_math<T>;
        tensor& round_() requires properties::can_float_math<T>;
        tensor& sin_() requires properties::can_float_math<T>;
        tensor& cos_() requires properties::can_float_math<T>;
        tensor& tan_() requires properties::can_float_math<T>;
        tensor& asin_() requires properties::can_float_math<T>;
        tensor& acos_() requires properties::can_float_math<T>;
        tensor& atan_() requires properties::can_float_math<T>;
        tensor& sinh_() requires properties::can_float_math<T>;
        tensor& cosh_() requires properties::can_float_math<T>;
        tensor& tanh_() requires properties::can_float_math<T>;
        tensor& asinh_() requires properties::can_float_math<T>;
        tensor& acosh_() requires properties::can_float_math<T>;
        tensor& atanh_() requires properties::can_float_math<T>;
        tensor& cbrt_() requires properties::can_float_math<T>;
        tensor& rsqrt_() requires properties::can_float_math<T>;
        tensor& reciprocal_() requires properties::can_float_math<T>;
        tensor& log2_() requires properties::can_float_math<T>;
        tensor& log10_() requires properties::can_float_math<T>;
        tensor& exp2_() requires properties::can_float_math<T>;
        tensor& clamp_(const T& lo, const T& hi) requires properties::can_order<T>;
        tensor& clamp_min_(const T& lo) requires properties::can_order<T>;
        tensor& clamp_max_(const T& hi) requires properties::can_order<T>;
        tensor& maximum_(const tensor& other) requires properties::can_order<T>;
        tensor& minimum_(const tensor& other) requires properties::can_order<T>;
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
        tensor& maximum_(const S& s) { return maximum_(full({}, detail::scalar_to<T>(s, "maximum_()"))); }
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
        tensor& minimum_(const S& s) { return minimum_(full({}, detail::scalar_to<T>(s, "minimum_()"))); }
        /// `x = x ^ e` in place, `e` a tensor (broadcast to `x`) or a number; nothing is recorded for autograd.
        tensor& pow_(const tensor& exponent) requires properties::can_float_math<T>;
        template<class S>
            requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_float_math<T>)
        tensor& pow_(const S& exponent) { return pow_(full({}, detail::scalar_to<T>(exponent, "pow_()"))); }

    private:
        friend struct autograd::access;
        friend struct detail::join_access;
        friend struct detail::inplace_access;

        /// A tensor over an existing storage with the given geometry.
        tensor(std::shared_ptr<device::cpu::storage<T>> data, geometry geo, cognitive::layout lay, bool read_only);
        /// Fresh storage for `shape`, elements uninitialised.
        tensor(detail::uninitialized_tag, shape_t shape, cognitive::layout lay);
        /// Fresh storage filled from values in logical order.
        tensor(detail::flat_tag, shape_t shape, std::span<const T> values, cognitive::layout lay);
        tensor(detail::flat_tag, detail::flat_list<T>&& flat, cognitive::layout lay);

        /// New handle with geometry `fn(geometry())`, no graph. `Fn: geometry(const geometry&)`.
        template<class Fn>
        tensor derive_plain(const Fn& fn, bool read_only) const;
        /// Same, plus the graph node named `name` when gradients are needed.
        template<class Fn>
        tensor derive_graph(const Fn& fn, bool read_only, std::string_view name) const;
        /// A view function on a non-const tensor keeps its read-only flag ...
        template<class Fn>
        tensor derive(const Fn& fn, std::string_view name) { return derive_graph(fn, read_only_, name); }
        /// ... on a const tensor the result is always a const view.
        template<class Fn>
        tensor derive(const Fn& fn, std::string_view name) const { return derive_graph(fn, true, name); }

        void copy_elements_from(const tensor& source);
        /// `this = op(this)` element by element, in place. `alg`, `alpha`, `beta`: the oneDNN primitive that does the same.
        template<class Op>
        void apply_unary_inplace(Op op, backend::unary_alg alg, std::string_view where, float alpha = 0, float beta = 0);
        /// `this = op(this, rhs)` in place, `rhs` broadcast to this shape.
        template<class Op>
        void apply_inplace(const tensor& rhs, Op op, std::string_view where);
        std::size_t element_position(std::span<const std::ptrdiff_t> indices) const;
        void warn_if_broadcast(std::string_view where) const;
        void init_leaf_grad();
        void require_storage(std::string_view where) const;
        void require_writable(std::string_view where) const;
        void require_in_place(std::string_view where) const;
        template<class Distribution>
        void generate(Distribution distribution);

        geometry geo_;
        std::size_t size_ = 1;
        cognitive::layout layout_ = cognitive::layout::row_major;
        bool read_only_ = false;
        std::shared_ptr<device::cpu::storage<T>> data_;
        std::shared_ptr<autograd::node<T>> grad_fn_;
    };

    // Class template argument deduction: `tensor t({{1.f, 2.f}, {3.f, 4.f}});`
    template<typename T> tensor(std::initializer_list<T>) -> tensor<T>;
    template<typename T> tensor(std::initializer_list<std::initializer_list<T>>) -> tensor<T>;
    template<typename T>
    tensor(std::initializer_list<std::initializer_list<std::initializer_list<T>>>) -> tensor<T>;
    template<typename T>
    tensor(std::initializer_list<std::initializer_list<
               std::initializer_list<std::initializer_list<T>>>>) -> tensor<T>;
}
