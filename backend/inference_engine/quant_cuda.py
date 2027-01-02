"""Own fused blockwise decode + FP32 dot product CUDA kernel."""
import ctypes as C
import numpy as np
from .cuda import Cuda, P, U, I, KERNEL
from .quant import STRIDE, BLOCKS

QKERNEL=b"""
__device__ float scale16(const unsigned char *p) {
    unsigned h=(unsigned)p[0]|((unsigned)p[1]<<8);
    unsigned e=(h>>10)&31, m=h&1023, sign=(h&32768)<<16;
    if(e==0) return (sign ? -1.f : 1.f)*ldexpf((float)m,-24);
    if(e==31) return __uint_as_float(sign|0x7f800000|(m<<13));
    return __uint_as_float(sign|((e+112)<<23)|(m<<13));
}
extern "C" __global__ void nv_qmv(const unsigned char *w,const float*x,float*y,int n,int kind) {
    __shared__ float sum[128];
    int row=blockIdx.x,t=threadIdx.x;
    int stride=kind==4?18:(kind==8?34:210), blk=kind==6?256:32, blocks=n/blk;
    float s=0.f;
    for(int col=t;col<n;col+=128) {
        if(kind==16) {s+=scale16(w+2*((long long)row*n+col))*x[col];continue;}
        const unsigned char*p=w+((long long)row*blocks+col/blk)*stride;
        int j=col%blk;
        int q;
        if(kind==4) {
            unsigned char z=p[2+j%16];
            q=(j<16 ? z&15 : z>>4)-8;
        } else if(kind==8) q=(int)((const signed char*)(p+2))[j];
        else {
            int half=j/128,group=(j%128)/32,lane=j%32;
            unsigned lo=p[half*64+(group%2)*32+lane];
            lo=group<2?lo&15:lo>>4;
            unsigned hi=(p[128+half*32+lane]>>(2*group))&3;
            q=(int)(lo+(hi<<4))-32;
            s+=scale16(p+208)*(float)((const signed char*)(p+192))[j/16]*(float)q*x[col];
            continue;
        }
        s+=scale16(p)*(float)q*x[col];
    }
    sum[t]=s;__syncthreads();
    for(int k=64;k>0;k/=2) {if(t<k) sum[t]+=sum[t+k];__syncthreads();}
    if(t==0)y[row]=sum[0];
}
"""


class QuantCuda(Cuda):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.qfn=P()
        try:self.check(self.driver.cuModuleGetFunction(C.byref(self.qfn),self.module,b"nv_qmv"))
        except BaseException:self.close();raise
    def _compile(self):return super()._compile(KERNEL+QKERNEL)
    def quant_matvec(self,ptr,shape,v,kind,*,after_launch=None):
        rows,n=shape
        v=np.ascontiguousarray(v,dtype=np.float32)
        block=1 if kind=="f16" else BLOCKS[kind]
        stride=2 if kind=="f16" else STRIDE[kind]
        if n%block or v.shape!=(n,) or self.views.get(ptr,self.alloc.get(ptr))!=rows*(n//block)*stride:
            raise ValueError("CUDA quant shape mismatch")
        if self.scratch is None:raise ValueError("quant scratch not prepared")
        x,y=self.scratch
        out=np.empty(rows,np.float32)
        if v.nbytes>self.alloc[x] or out.nbytes>self.alloc[y]:raise ValueError("quant scratch cap")
        self.check(self.driver.cuMemcpyHtoD_v2(x,v.ctypes.data,v.nbytes));self.h2d+=v.nbytes
        p,xp,yp,nn,kk=U(ptr),U(x),U(y),I(n),I({"q4_0":4,"q8_0":8,"q6_k":6,"f16":16}[kind])
        args=(P*5)(*(C.cast(C.byref(a),P) for a in (p,xp,yp,nn,kk)))
        self.check(self.driver.cuLaunchKernel(self.qfn,rows,1,1,128,1,1,0,None,args,None))
        try:
            if after_launch is not None:after_launch()
        finally:self.check(self.driver.cuCtxSynchronize())
        self.check(self.driver.cuMemcpyDtoH_v2(out.ctypes.data,y,out.nbytes))
        self.d2h+=out.nbytes;self.calls+=1
        return out




