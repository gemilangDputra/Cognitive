# Threading

Element data is protected by a lock. The tensor object that points to it is not.

| Situation | Safe? |
| --- | --- |
| Several threads read the same tensor or storage | Yes |
| One thread writes while others read the same storage, through library calls | Yes, they wait for each other |
| Several threads run `+=` on tensors that share a storage (grad off) | Yes, each call writes under an exclusive lock |
| One thread assigns to a tensor object that another thread is using | **No** |
| Separate forward and backward passes that share leaf parameters | Yes, gradient accumulation is locked |
| `backward()` on the **same** graph from two threads | **No** |

## Storage and views

A tensor and its views share one storage with one reader/writer lock. Writing through a view therefore blocks readers of every other view, even if the elements do not overlap.

A lock covers **one call**, not a sequence of calls:

```cpp
x(0) = static_cast<float>(x(0)) + 1.0f;   // read, then write: another thread can get in between
x += 1.0f;                                // one locked write
```

Use your own mutex when several calls must happen as one step.

## Tensor objects

The shape, `requires_grad` and the autograd history belong to the tensor object and have no lock. The rule is the same as for `std::shared_ptr`: each thread may use its own copy of a handle, but changing one object while another thread uses it needs your own synchronization.

Copying a tensor is cheap and shares the storage. Use `copy()` for independent data.

## Direct access

`request_read()` and `request_write()` hand out a pointer and hold the lock while the returned object lives. The lock is **not recursive**:

- Do not call another operation on the same storage while you hold a write access.
- Do not request write access while you already hold any access to that storage.
- Keep the access in a small scope.

```cpp
{
    auto access = x.request_write();
    float* data = access.data();   // start of the storage; add x.offset()
    // ...
}                                  // lock released here
```

Breaking these rules can deadlock. See also [Memory](memory.md).

## Autograd

- Grad mode is **per thread**. A new thread starts with recording on, even inside a `no_grad_guard` of its parent. Put a guard in the thread itself.
- Update shared parameters only while no other thread is running a forward or backward pass that uses them. Otherwise the backward can fail with `E0506`.

## Other shared state

- **Random numbers:** one engine for the whole library, protected by a mutex. `seed()` gives repeatable results only if the threads draw in the same order.
- **Logger and backend switches:** safe to use from any thread. They are global.

## Threads started by the library

Large native matrix products split their work across the hardware threads. Some kernels of the learn (convolution) and vision (blur, remap) modules do too. There is no library-wide thread limit.

BLAS and oneDNN have their own pools. If you already run your own worker threads, limit them to avoid oversubscription:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./my_app
```
