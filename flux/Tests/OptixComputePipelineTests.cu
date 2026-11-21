#include <cstdint>

extern "C" {
__device__ std::uint32_t gSymbolBuffer[4]{10U, 20U, 30U, 40U};
__device__ std::uint32_t gSymbolValue{0U};
}

extern "C" __global__ void readSymbolValue(std::uint32_t *output) {
    if (threadIdx.x == 0U && blockIdx.x == 0U)
        *output = gSymbolValue;
}

extern "C" __global__ void writeSymbolAndOffset(std::uint32_t *output, std::uint32_t addend) {
    if (threadIdx.x != 0U || blockIdx.x != 0U)
        return;

    for (unsigned int index = 0U; index < 4U; ++index)
        output[index] = gSymbolBuffer[index] + addend;
    gSymbolBuffer[3] = 444U;
}

extern "C" __global__ void writeSentinel(std::uint32_t *output, std::uint32_t value) {
    if (threadIdx.x == 0U && blockIdx.x == 0U)
        *output = value;
}

extern "C" __global__ void
sumDynamicSharedWithSymbol(std::uint32_t const *input, std::uint32_t count, std::uint32_t *output) {
    extern __shared__ std::uint32_t scratch[];
    auto const tid = threadIdx.x;
    for (std::uint32_t i = tid; i < count; i += blockDim.x)
        scratch[i] = input[i] + gSymbolBuffer[1U + (i % 2U)];
    __syncthreads();

    if (tid == 0U) {
        std::uint32_t total{0U};
        for (std::uint32_t i = 0U; i < count; ++i)
            total += scratch[i];
        *output = total;
        gSymbolBuffer[3] = total;
    }
}
