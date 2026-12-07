#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

__device__ float uniform_first(unsigned long long seed, unsigned long long sequence,
                               unsigned long long offset) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, sequence, offset, &state);
    float u = curand_uniform4(&state).x;
    return u == 1.f ? 0.f : u;
}

__device__ float corruption_probability(float u, double a, double b, double c) {
    // Invert the exponential-peak CDF from its convex side.
    double t = 1.;
    double base = exp(-b);
    for (int i = 0; i < 16; ++i) {
        double e = exp(b * (t - 1.));
        t -= (c * t + (a / b) * (e - base) - u) / (c + a * e);
    }
    return __fadd_rn(__fmul_rn(0.995f, static_cast<float>(t)), 0.005f);
}

__global__ void sample_sets(const int64_t* seeds, float* probabilities, int count,
                            double a, double b, double c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        probabilities[i] = corruption_probability(uniform_first(seeds[i], 0, 0), a, b, c);
}

__global__ void corrupt(const int64_t* ids, const bool* eligible, const int64_t* cell_seeds,
                        const float* set_probabilities, int64_t* noisy, bool* selected, float* probability,
                        int length, int group, int prefix, int stop, int mask_token) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= length) return;
    float p = set_probabilities[row / group];
    int64_t index = static_cast<int64_t>(row) * length + col;
    bool valid = eligible[index];
    // The initial scalar time draw advances each cell's mask stream by four lanes.
    bool pick = valid && uniform_first(cell_seeds[row], col, 4) < p;
    selected[index] = pick;
    probability[index] = valid ? p : 0.f;
    noisy[index] = (pick || (!valid && col >= prefix && col < stop)) ? mask_token : ids[index];
}

extern "C" int corrupt_counts(const int64_t* ids, const bool* eligible, const int64_t* cell_seeds,
                              const int64_t* set_seeds, float* set_probabilities, int64_t* noisy,
                              bool* selected, float* probability,
                              int rows, int length, int group, int prefix, int stop, int mask_token,
                              double a, double b, double c, cudaStream_t stream) {
    int groups = rows / group;
    sample_sets<<<(groups + 31) / 32, 32, 0, stream>>>(set_seeds, set_probabilities, groups, a, b, c);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    corrupt<<<dim3((length + 255) / 256, rows), 256, 0, stream>>>(
        ids, eligible, cell_seeds, set_probabilities, noisy, selected, probability, length, group, prefix,
        stop, mask_token);
    return static_cast<int>(cudaGetLastError());
}
