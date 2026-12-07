#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Each aligned 128-bit transaction carries eight adjacent BF16 channels.
union Pack {
    uint4 word;
    __nv_bfloat16 lane[8];
    __device__ Pack() {}
};

template<bool Backward>
__global__ void gate(const uint4* packed, const uint4* gradient, uint4* output,
                     int vectors, int vectors_per_half) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    int offset = i + (i / vectors_per_half) * vectors_per_half;
    Pack g, v, dy, left, right;
    g.word = packed[offset];
    v.word = packed[offset + vectors_per_half];
    if (Backward) dy.word = gradient[i];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(g.lane[j]);
        float value = __bfloat162float(v.lane[j]);
        float sigmoid = __fdividef(1.f, 1.f + __expf(-x));
        float silu = x * sigmoid;
        if (Backward) {
            float grad = __bfloat162float(dy.lane[j]);
            float derivative = sigmoid * (1.f + x * (1.f - sigmoid));
            left.lane[j] = __float2bfloat16_rn((derivative * grad) * value);
            right.lane[j] = __float2bfloat16_rn(grad * silu);
        } else {
            left.lane[j] = __float2bfloat16_rn(silu * value);
        }
    }
    if (Backward) {
        output[offset] = left.word;
        output[offset + vectors_per_half] = right.word;
    } else {
        output[i] = left.word;
    }
}

extern "C" int run_gate(const uint4* packed, const uint4* gradient, uint4* output,
                        int rows, int half_width, int threads, cudaStream_t stream) {
    int vectors_per_half = half_width / 8;
    int count = rows * vectors_per_half;
    int grid = (count + threads - 1) / threads;
    if (gradient)
        gate<true><<<grid, threads, 0, stream>>>(packed, gradient, output, count, vectors_per_half);
    else
        gate<false><<<grid, threads, 0, stream>>>(packed, nullptr, output, count, vectors_per_half);
    return static_cast<int>(cudaGetLastError());
}
