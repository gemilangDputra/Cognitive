// Small kernels of the device layer (tests/test_opencl.cpp). Build with -DT=<type>.
__kernel void add(__global const T* a, __global const T* b, __global T* out) {
    const size_t i = get_global_id(0);
    out[i] = a[i] + b[i];
}

__kernel void scale(__global const T* in, __global T* out, const T factor) {
    const size_t i = get_global_id(0);
    out[i] = in[i] * factor;
}
