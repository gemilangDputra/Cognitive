// Linear algebra kernels of tensor<T, device::kind::opencl> (host side: kernel/impl/linalg_opencl.hpp).
// Options: -DT=float or -DT=double (with -DCOGNITIVE_FP64).
// Every buffer holds a packed row-major batch of matrices; matrix b of a `rows x cols` batch starts at
// b * rows * cols. One launch does one elimination step for the whole batch: the queue is in order, so
// a loop of launches on the host needs no waiting between the steps.
#ifdef COGNITIVE_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define EPS DBL_EPSILON
#else
#define EPS FLT_EPSILON
#endif

// ---- LU with partial pivoting (solve, inv, det, lu) --------------------------------------------
// The pivot row of column k of every matrix (the first largest magnitude, as on the CPU). One work-item
// per matrix. `info` keeps the 1-based column of the first pivot that is exactly zero.
__kernel void lu_pivot(__global const T* w, __global int* pivot, __global int* info, const ulong rows,
                       const ulong cols, const ulong k, const ulong steps) {
    const size_t b = get_global_id(0);
    __global const T* a = w + b * rows * cols;
    ulong best = k;
    T largest = fabs(a[k * cols + k]);
    for (ulong i = k + 1; i < rows; ++i) {
        const T v = fabs(a[i * cols + k]);
        if (v > largest) { largest = v; best = i; }
    }
    pivot[b * steps + k] = (int)best;
    if (largest == (T)0 && info[b] == 0) info[b] = (int)k + 1;
}

// Swaps row k with the pivot row, one work-item per matrix and column.
__kernel void lu_swap(__global T* w, __global const int* pivot, const ulong rows, const ulong cols,
                      const ulong k, const ulong steps) {
    const size_t b = get_global_id(0) / cols;
    const size_t c = get_global_id(0) % cols;
    const ulong p = (ulong)pivot[b * steps + k];
    if (p == k) return;
    __global T* a = w + b * rows * cols;
    const T held = a[k * cols + c];
    a[k * cols + c] = a[p * cols + c];
    a[p * cols + c] = held;
}

// The factors below the pivot. A zero pivot means the whole column is zero: nothing to do.
__kernel void lu_factors(__global T* w, const ulong rows, const ulong cols, const ulong k) {
    const ulong below = rows - k - 1;
    const size_t b = get_global_id(0) / below;
    const ulong i = k + 1 + get_global_id(0) % below;
    __global T* a = w + b * rows * cols;
    const T pivot = a[k * cols + k];
    if (pivot != (T)0) a[i * cols + k] /= pivot;
}

__kernel void lu_update(__global T* w, const ulong rows, const ulong cols, const ulong k) {
    const ulong below = rows - k - 1;
    const ulong right = cols - k - 1;
    const size_t g = get_global_id(0);
    const size_t b = g / (below * right);
    const ulong i = k + 1 + (g / right) % below;
    const ulong j = k + 1 + g % right;
    __global T* a = w + b * rows * cols;
    a[i * cols + j] -= a[i * cols + k] * a[k * cols + j];
}

// ---- back substitution on an eliminated [U | Y] (n x cols): Y becomes X --------------------------
__kernel void back_divide(__global T* w, const ulong n, const ulong cols, const ulong k) {
    const ulong nrhs = cols - n;
    const size_t b = get_global_id(0) / nrhs;
    const ulong c = n + get_global_id(0) % nrhs;
    __global T* a = w + b * n * cols;
    a[k * cols + c] /= a[k * cols + k];
}

__kernel void back_update(__global T* w, const ulong n, const ulong cols, const ulong k) {
    const ulong nrhs = cols - n;
    const size_t g = get_global_id(0);
    const size_t b = g / (k * nrhs);
    const ulong i = (g / nrhs) % k;
    const ulong c = n + g % nrhs;
    __global T* a = w + b * n * cols;
    a[i * cols + c] -= a[i * cols + k] * a[k * cols + c];
}

// ---- Cholesky (right looking, lower triangle) --------------------------------------------------
__kernel void cholesky_pivot(__global T* w, __global int* info, const ulong n, const ulong j) {
    const size_t b = get_global_id(0);
    __global T* a = w + b * n * n;
    T d = a[j * n + j];
    if (!(d > (T)0)) {   // reported by the host; 1 keeps the rest of the work finite
        if (info[b] == 0) info[b] = (int)j + 1;
        d = (T)1;
    }
    a[j * n + j] = sqrt(d);
}

__kernel void cholesky_column(__global T* w, const ulong n, const ulong j) {
    const ulong below = n - j - 1;
    const size_t b = get_global_id(0) / below;
    const ulong i = j + 1 + get_global_id(0) % below;
    __global T* a = w + b * n * n;
    a[i * n + j] /= a[j * n + j];
}

__kernel void cholesky_update(__global T* w, const ulong n, const ulong j) {
    const ulong below = n - j - 1;
    const size_t g = get_global_id(0);
    const size_t b = g / (below * below);
    const ulong i = j + 1 + (g / below) % below;
    const ulong c = j + 1 + g % below;
    if (c > i) return;
    __global T* a = w + b * n * n;
    a[i * n + c] -= a[i * n + j] * a[c * n + j];
}

// ---- parts of a matrix -------------------------------------------------------------------------
// out (rows x cols) from the same positions of in (in_rows x in_cols). PART:
//   0 unit lower (the L of LU)   1 upper (U)   2 lower   3 lower with a halved diagonal
//   4 identity (`in` is not read)
__kernel void take_part(__global const T* in, __global T* out, const ulong rows, const ulong cols,
                        const ulong in_rows, const ulong in_cols, const uint part) {
    const size_t g = get_global_id(0);
    const size_t b = g / (rows * cols);
    const ulong i = (g / cols) % rows;
    const ulong j = g % cols;
    const size_t at = b * in_rows * in_cols + i * in_cols + j;
    T value = (T)0;
    if (part == 4) value = i == j ? (T)1 : (T)0;
    else if (part == 1) { if (j >= i) value = in[at]; }
    else if (j < i) value = in[at];
    else if (j == i) value = part == 0 ? (T)1 : (part == 2 ? in[at] : in[at] / (T)2);
    out[g] = value;
}

// ---- Householder QR ----------------------------------------------------------------------------
// The reflector H = I - 2 v v^T of column j, v in row j of `vs` (steps x m); v = 0 means H = I.
// Column j of w becomes (.., beta, 0, ..). Scaled, so the squares do not overflow.
__kernel void qr_reflector(__global T* w, __global T* vs, const ulong m, const ulong n, const ulong j,
                           const ulong steps) {
    const size_t b = get_global_id(0);
    __global T* a = w + b * m * n;
    __global T* v = vs + b * steps * m + j * m;
    for (ulong i = 0; i < m; ++i) v[i] = (T)0;
    T scale = (T)0;
    for (ulong i = j; i < m; ++i) scale = max(scale, (T)fabs(a[i * n + j]));
    if (scale == (T)0) return;
    T sum = (T)0;
    for (ulong i = j; i < m; ++i) {
        v[i] = a[i * n + j] / scale;
        sum += v[i] * v[i];
    }
    T alpha = sqrt(sum);
    if (!(v[j] < (T)0)) alpha = -alpha;   // opposite sign of v[j]: no cancellation
    v[j] -= alpha;
    sum = (T)0;
    for (ulong i = j; i < m; ++i) sum += v[i] * v[i];
    const T norm = sqrt(sum);
    for (ulong i = j; i < m; ++i) v[i] /= norm;
    a[j * n + j] = alpha * scale;
    for (ulong i = j + 1; i < m; ++i) a[i * n + j] = (T)0;
}

// x (m x cols) <- H_j x on the columns from `first` on, one work-item per matrix and column.
__kernel void qr_apply(__global T* x, __global const T* vs, const ulong m, const ulong cols, const ulong j,
                       const ulong steps, const ulong first) {
    const ulong wide = cols - first;
    const size_t b = get_global_id(0) / wide;
    const ulong c = first + get_global_id(0) % wide;
    __global T* a = x + b * m * cols;
    __global const T* v = vs + b * steps * m + j * m;
    T dot_ = (T)0;
    for (ulong i = j; i < m; ++i) dot_ += v[i] * a[i * cols + c];
    const T twice = dot_ + dot_;
    for (ulong i = j; i < m; ++i) a[i * cols + c] -= twice * v[i];
}

// ---- Hessenberg reduction (schur, eig) ---------------------------------------------------------
// Reflector of column k below the diagonal of the n x n matrix, stored as row k + 1 of vs (count x n x n),
// which is where qr_apply with j = k + 1 reads it. Column k is replaced by its reduced form.
__kernel void hess_reflector(__global T* w, __global T* vs, const ulong n, const ulong k) {
    const size_t b = get_global_id(0);
    const ulong j = k + 1;
    __global T* a = w + b * n * n;
    __global T* v = vs + b * n * n + j * n;
    for (ulong i = 0; i < n; ++i) v[i] = (T)0;
    T scale = (T)0;
    for (ulong i = j; i < n; ++i) scale = max(scale, (T)fabs(a[i * n + k]));
    if (scale == (T)0) return;
    T sum = (T)0;
    for (ulong i = j; i < n; ++i) {
        v[i] = a[i * n + k] / scale;
        sum += v[i] * v[i];
    }
    T alpha = sqrt(sum);
    if (!(v[j] < (T)0)) alpha = -alpha;
    v[j] -= alpha;
    sum = (T)0;
    for (ulong i = j; i < n; ++i) sum += v[i] * v[i];
    const T norm = sqrt(sum);
    for (ulong i = j; i < n; ++i) v[i] /= norm;
    // Column k is not touched by the two updates below: qr_apply starts at column j.
    a[j * n + k] = alpha * scale;
    for (ulong i = j + 1; i < n; ++i) a[i * n + k] = (T)0;
}

// x <- x H_j on every row, one work-item per matrix and row.
__kernel void hess_apply_right(__global T* x, __global const T* vs, const ulong n, const ulong j) {
    const size_t b = get_global_id(0) / n;
    __global T* row = x + b * n * n + (get_global_id(0) % n) * n;
    __global const T* v = vs + b * n * n + j * n;
    T dot_ = (T)0;
    for (ulong i = j; i < n; ++i) dot_ += row[i] * v[i];
    const T twice = dot_ + dot_;
    for (ulong i = j; i < n; ++i) row[i] -= twice * v[i];
}

// ---- Jacobi iterations (svd, eigh) -------------------------------------------------------------
// A round-robin tournament over the n columns: players / 2 disjoint pairs rotate at once (players is n
// rounded up to even; a pair with the extra player sits out). players - 1 rounds are a sweep.
// Pair k of a round, with *p < *q; false when it sits out.
bool pair_of(ulong k, ulong round_, ulong players, ulong n, ulong* p, ulong* q) {
    const ulong ring = players - 1;
    const ulong x = k == 0 ? round_ : (round_ + k) % ring;
    const ulong y = k == 0 ? ring : (round_ + ring - k) % ring;
    *p = min(x, y);
    *q = max(x, y);
    return *q < n;
}

// The rotation (c, s) that zeroes the off-diagonal entry `gamma` of [[alpha, gamma], [gamma, beta]].
void rotation(T alpha, T beta, T gamma, T* c, T* s) {
    const T zeta = (beta - alpha) / ((T)2 * gamma);
    const T t = (zeta < (T)0 ? (T)-1 : (T)1) / (fabs(zeta) + sqrt((T)1 + zeta * zeta));
    *c = (T)1 / sqrt((T)1 + t * t);
    *s = *c * t;
}

// One-sided (svd): w (m x n) converges to U diag(s), v (n x n) collects the rotations. The rule is that of
// the CPU kernel. One work-item per matrix and pair.
__kernel void jacobi_round(__global T* w, __global T* v, __global const T* negligible_sq, __global int* rotated,
                           const ulong m, const ulong n, const ulong players, const ulong round_) {
    const ulong pairs = players / 2;
    const size_t b = get_global_id(0) / pairs;
    ulong p, q;
    if (!pair_of(get_global_id(0) % pairs, round_, players, n, &p, &q)) return;
    __global T* a = w + b * m * n;
    __global T* r = v + b * n * n;
    T alpha = (T)0, beta = (T)0, gamma = (T)0;
    for (ulong i = 0; i < m; ++i) {
        const T wp = a[i * n + p], wq = a[i * n + q];
        alpha += wp * wp;
        beta += wq * wq;
        gamma += wp * wq;
    }
    if (alpha <= negligible_sq[b] || beta <= negligible_sq[b]) return;   // a (numerically) zero column
    if (gamma == (T)0 || !(fabs(gamma) > EPS * sqrt(alpha) * sqrt(beta))) return;
    T c, s;
    rotation(alpha, beta, gamma, &c, &s);
    for (ulong i = 0; i < m; ++i) {
        const T wp = a[i * n + p], wq = a[i * n + q];
        a[i * n + p] = c * wp - s * wq;
        a[i * n + q] = s * wp + c * wq;
    }
    for (ulong i = 0; i < n; ++i) {
        const T vp = r[i * n + p], vq = r[i * n + q];
        r[i * n + p] = c * vp - s * vq;
        r[i * n + q] = s * vp + c * vq;
    }
    rotated[b] = 1;   // several work-items may write the same value
}

// Two-sided (eigh), a symmetric: a <- J^T a J and v <- v J in three launches per round, so that no
// work-item reads what another one writes. First the angle of every pair, (1, 0) for none.
__kernel void jacobi_angles(__global const T* w, __global const T* negligible, __global T* angles,
                            __global int* rotated, const ulong n, const ulong players, const ulong round_) {
    const size_t g = get_global_id(0);
    const size_t b = g / (players / 2);
    ulong p, q;
    T c = (T)1, s = (T)0;
    if (pair_of(g % (players / 2), round_, players, n, &p, &q)) {
        __global const T* a = w + b * n * n;
        const T gamma = a[p * n + q];
        if (fabs(gamma) > negligible[b]) {
            rotation(a[p * n + p], a[q * n + q], gamma, &c, &s);
            rotated[b] = 1;
        }
    }
    angles[2 * g] = c;
    angles[2 * g + 1] = s;
}

// Applies the angles to the columns (side 0) or the rows (side 1) of n x n matrices: one work-item per
// matrix, pair and line.
__kernel void jacobi_apply(__global T* x, __global const T* angles, const ulong n, const ulong players,
                           const ulong round_, const uint side) {
    const ulong pairs = players / 2;
    const size_t g = get_global_id(0);
    const size_t b = g / (pairs * n);
    const ulong k = (g / n) % pairs;
    const ulong i = g % n;
    ulong p, q;
    if (!pair_of(k, round_, players, n, &p, &q)) return;
    const T c = angles[2 * (b * pairs + k)], s = angles[2 * (b * pairs + k) + 1];
    __global T* a = x + b * n * n;
    const ulong at_p = side == 0 ? i * n + p : p * n + i;
    const ulong at_q = side == 0 ? i * n + q : q * n + i;
    const T ap = a[at_p], aq = a[at_q];
    a[at_p] = c * ap - s * aq;
    a[at_q] = s * ap + c * aq;
}

// out[:, k] = in[:, order[k]] * scale[k], for `rows x cols` matrices.
__kernel void gather_columns(__global const T* in, __global T* out, __global const int* order,
                             __global const T* scale, const ulong rows, const ulong cols) {
    const size_t g = get_global_id(0);
    const size_t b = g / (rows * cols);
    const ulong i = (g / cols) % rows;
    const ulong k = g % cols;
    out[g] = in[b * rows * cols + i * cols + (ulong)order[b * cols + k]] * scale[b * cols + k];
}
