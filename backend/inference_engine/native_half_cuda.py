"""Native CUDA FP16 scale conversion in quantized kernels; same encoded weight
data and FP32 accumulation, no approximation. Candidate GraphCuda subclass."""
from .cuda import Cuda,KERNEL
from .quant_cuda import QKERNEL
from .warp_cuda import WARP
from .graph_cuda import GraphCuda,GRAPH_SOURCE

FAST_SCALE=b"""
__device__ float scale16(const unsigned char *p) {
    unsigned short h=(unsigned short)((unsigned)p[0]|((unsigned)p[1]<<8));
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(h));
    return result;
}
"""
QFAST=FAST_SCALE+QKERNEL[QKERNEL.index(b'extern "C" __global__'):]

class NativeHalfGraphCuda(GraphCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QFAST+WARP+GRAPH_SOURCE)
