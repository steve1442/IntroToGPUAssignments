// Minimal stand-in for cuda_runtime.h so g++ can compile the kernels for the CPU.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstring>

#define __global__
#define __device__
#define __host__
#define __constant__ static
#define __forceinline__ inline
#define __launch_bounds__(...)

typedef int cudaError_t;
typedef void* cudaStream_t;
static const cudaError_t cudaSuccess = 0;

inline const char* cudaGetErrorString(cudaError_t) {
    return "host emulation";
}

inline cudaError_t cudaGetLastError() {
    return cudaSuccess;
}

// Constant memory is a plain static variable here
template <class T>
inline cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t bytes) {
    std::memcpy(&symbol, src, bytes);
    return cudaSuccess;
}

// Per-thread launch indices
struct uint3_host {
    unsigned x = 0, y = 0, z = 0;
};
inline thread_local uint3_host blockIdx, threadIdx, blockDim;

inline float rsqrtf(float x) {
    return 1.0f / std::sqrt(x);
}
