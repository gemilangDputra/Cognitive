# Memory Management and Threading

CPU storage is in `<cognitive/device/cpu/storage.hpp>` (namespace `cognitive::device::cpu`).

## Ownership

A tensor holds its geometry and a shared pointer to a `storage<T>`, which owns an aligned buffer, a reader/writer lock and a version counter. Views share storage. The buffer is freed with its last owner, so a small view keeps a large buffer alive; use `copy()` to release it.

- Default alignment is 64 bytes.
- Trivial element types start uninitialized. Use `zeros` or `full` when you need values.

## Direct access

```cpp
{
    auto read = a.request_read();                 // shared lock
    const float* first = read.data() + a.offset();
}
{
    auto write = a.request_write();               // exclusive lock
    write.data()[a.offset()] = 1.0f;
}
```

`data()` points to the start of the storage, not the view. Apply `offset()` and `stride()`.

The lock is **not recursive**: while you hold a write access, call no other operation on that storage. Keep accesses short.

## Thread safety

| Situation | Safe |
| --- | --- |
| Concurrent reads | Yes |
| Library writes and reads on one storage | Yes, they wait for each other |
| Assigning a tensor object another thread is using | No |
| `backward()` on one graph from two threads | No |

A lock covers one call, not a sequence. Protect read-modify-write sequences with your own mutex.

## Library threads

Large native matrix products and some Learn and Vision kernels use multiple threads. BLAS and oneDNN have their own pools (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`).
