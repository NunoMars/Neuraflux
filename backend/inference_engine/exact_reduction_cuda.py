"""FP16 hardware conversion and warp-tail reduction preserving FP32 lane order.
Only finite Q4 scales are admitted by the GGUF engine; fixture tests cover signs
and subnormals. Old kernels remain callable for paired measurement.
"""
from .cuda import Cuda,KERNEL,P
from .quant_cuda import QKERNEL
from .q4_burst_cuda import SOURCE as S4
from .q4_burst8_cuda import SOURCE as S8
from .dual_q4_nvme import DualQ4Cuda
import ctypes as C

CONVERSION=b'''
__device__ float scale16_hw(const unsigned char *p) {
    unsigned short h=(unsigned short)((unsigned)p[0]|((unsigned)p[1]<<8));
    float x; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h)); return x;
}
'''

def burst(source,width,name):
    source=source.replace(b'nv_q4burst',name).replace(b'scale16(p)',b'scale16_hw(p)')
    start=source.index(b'    for(int d=64;')
    end=source.index(b'\n}',start)
    return source[:start]+f'''
    if(t<64) {{
        #pragma unroll
        for(int k=0;k<{width};k++)if(k<count)sum[k][t]+=sum[k][t+64];
    }}
    __syncthreads();
    if(t<32) {{
        #pragma unroll
        for(int k=0;k<{width};k++)if(k<count) {{
            float z=sum[k][t]+sum[k][t+32];
            #pragma unroll
            for(int d=16;d>0;d/=2)z+=__shfl_down_sync(0xffffffff,z,d);
            if(t==0)y[(long long)k*rows+row]=z;
        }}
    }}'''.encode()+source[end:]

class ExactReductionCuda(DualQ4Cuda):
    def _compile(self):
        return Cuda._compile(self,KERNEL+QKERNEL+S8+S4.replace(b'nv_q4burst',b'nv_q4burst4')+CONVERSION+burst(S4,4,b'nv_exact4')+burst(S8,8,b'nv_exact8'))
    def __init__(self,*args,**kwargs):
        self.fast_reduction=False
        super().__init__(*args,**kwargs)
        try:
            self.fast4=P();self.fast8=P()
            self.check(self.driver.cuModuleGetFunction(C.byref(self.fast4),self.module,b'nv_exact4'))
            self.check(self.driver.cuModuleGetFunction(C.byref(self.fast8),self.module,b'nv_exact8'))
        except BaseException:self.close();raise
    def q4_positions(self,p,shape,x,width,*,after_launch=None):
        if not self.fast_reduction:return super().q4_positions(p,shape,x,width,after_launch=after_launch)
        a,b=self.fn4,self.fn8
        self.fn4,self.fn8=self.fast4,self.fast8
        try:return super().q4_positions(p,shape,x,width,after_launch=after_launch)
        finally:self.fn4,self.fn8=a,b
