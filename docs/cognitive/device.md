# Memory

How tensors own, share and protect their data. The code is in `include/cognitive/device/cpu/` (namespace `cognitive::device::cpu`). `device/kind.hpp` holds `device::kind` (`cpu`, `opencl`, `cuda`), a preparation for accelerators; only `cpu` is implemented.

- [Philosophy](#philosophy)
- [Layers](#layers)
- [Ownership and views](#ownership-and-views)
- [Allocation](#allocation)
- [Access and locking](#access-and-locking)
- [Versions](#versions)
- [Rules for kernel authors](#rules-for-kernel-authors)
- [Trade-offs](#trade-offs)

## Philosophy

- **One object, one lifetime.** Storage is reference counted. You never free tensor memory yourself.
- **Views never copy.** A copy of the data happens when you ask for it with `copy()`.
- **No access without a lock.** Elements are reached through access objects that hold the lock.
- **Safety before speed.** Locking has a cost, and Cognitive accepts it so that shared storage stays safe across threads.

## Layers

```text
tensor<T>        geometry (shape, stride, offset) + layout + read-only flag + graph node
    │ shared_ptr
storage<T>       size + alignment + reader/writer lock + version
    │ unique_ptr with aligned_deleter
raw buffer       aligned memory
```

The storage knows nothing about shapes. The geometry knows nothing about the element type. This keeps views cheap: they are pure functions from one geometry to another.

## Ownership and views

```cpp
auto a = cognitive::tensor<float>::zeros({2, 3});

auto b = a;                  // same storage
auto t = a.transpose(0, 1);  // same storage, other geometry
auto c = a.copy();           // new storage
```

`a.shares_storage_with(t)` is true and `a.shares_storage_with(c)` is false. The buffer is freed when the last handle and the last access object are gone. A small view therefore keeps the whole buffer alive; use `copy()` to let a large one go.

`as_const()` gives a view that cannot be written (error `E0302`). It does not freeze the data: other handles can still change it.

## Allocation

- The default alignment is 64 bytes: one cache line, and suitable for AVX-512. An element type with a stricter alignment gets its own.
- Trivially default constructible types, such as `float`, start **uninitialized**. Use `zeros` or `full` when you need a value.
- Other types are value-initialized and destroyed with the storage. If a constructor throws, the elements already built are destroyed.
- A size that would overflow is rejected before allocating.

## Access and locking

```cpp
{
    auto read = a.request_read();              // shared lock
    const float* first = read.data() + a.offset();
}                                              // released here
{
    auto write = a.request_write();            // exclusive lock
    write.data()[a.offset()] = 1.0f;
}
```

`data()` points to the start of the storage, not of the view. Add `offset()` and follow `stride()`.

Many readers or one writer may hold the lock. An access object also keeps the storage alive, and releases the lock before it can free the storage.

The lock protects **one access**, not a sequence of operations. If two threads must read, compute and write back as one step, you need your own synchronization.

## Versions

Each write access increases the storage version by one. It counts permissions to write, not actual changes. [Autograd](autograd.md#saved-tensors-and-versions) uses it to detect values that changed after the forward pass.

## Rules for kernel authors

The lock is not recursive.

1. Never ask for write access while the same thread already holds any access to that storage.
2. Two tensors may be views of one storage. Lock it only once.
3. Lock two different storages in a fixed order, by `storage_id()` address. `detail::paired_read` does this for two reads.
4. If an output shares storage with an input, copy the input first.
5. Keep access objects short-lived.

Breaking these rules can deadlock. Do not rely on the library to detect it.

## Trade-offs

| Choice | Gain | Cost |
| --- | --- | --- |
| One lock per storage | Simple and hard to misuse | Threads writing to separate slices still wait for each other |
| Shared storage for views | No hidden copies | A small view can keep a large buffer alive |
| Uninitialized numeric buffers | No wasted writes | Read before write gives garbage |
| Version per storage | Cheap check | Can report a change in an unrelated slice |

## Tensor and device

`x.device()` is `device::kind::cpu`. `x.to(device::kind::cpu)` returns the same handle; the runtime form raises for other targets. To change device use the compile-time form, `x.to<device::kind::opencl>()`, which returns an OpenCL tensor (opencl.md).
