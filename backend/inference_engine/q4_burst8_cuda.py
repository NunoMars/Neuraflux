"""Experimental 1--8 position Q4 projection sharing the exact same FP32 reduction.
Each thread walks the *same* columns in the same order as nv_qmv. Only the
encoded weight load is shared across positions. NVRTC --fmad=false remains.
"""
import ctypes as C
import numpy as np
from .cuda import Cuda,KERNEL,P,U,I
from .quant_cuda import QKERNEL
from .elastic_async_decode import AsyncQuantCuda
SOURCE=b"""
extern "C" __global__ void nv_q4burst(const unsigned char*w,const float*x,float*y,int rows,int n,int count){
    __shared__ float sum[8][128];
    int row=blockIdx.x,t=threadIdx.x,blocks=n/32;
    float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for(int col=t;col<n;col+=128){
        const unsigned char*p=w+((long long)row*blocks+col/32)*18;
        int j=col%32;unsigned char z=p[2+j%16];
        int q=(j<16 ? z&15 : z>>4)-8;
        float weight=scale16(p)*(float)q;
        #pragma unroll
        for(int k=0;k<8;k++)if(k<count)acc[k]+=weight*x[(long long)k*n+col];
    }
    #pragma unroll
    for(int k=0;k<8;k++)sum[k][t]=acc[k];
    __syncthreads();
    for(int d=64;d>0;d/=2){
        if(t<d){
            #pragma unroll
            for(int k=0;k<8;k++)if(k<count)sum[k][t]+=sum[k][t+d];
        }
        __syncthreads();
    }
    if(t==0){
        #pragma unroll
        for(int k=0;k<8;k++)if(k<count)y[(long long)k*rows+row]=sum[k][0];
    }
}
"""
class Q4Burst8Cuda(AsyncQuantCuda):
    def __init__(self,*args,**kwargs):
        self.burst_scratch=None;self.burst_calls=0
        super().__init__(*args,**kwargs)
        try:self.bfn=P();self.check(self.driver.cuModuleGetFunction(C.byref(self.bfn),self.module,b"nv_q4burst"))
        except BaseException:self.close();raise
    def _compile(self):return Cuda._compile(self,KERNEL+QKERNEL+SOURCE)
    def prepare_burst(self,max_in,max_out):
        if self.burst_scratch is not None:raise ValueError("burst scratch already prepared")
        x=self.malloc(32*max_in)
        try:y=self.malloc(32*max_out)
        except BaseException:self.free(x);raise
        self.burst_scratch=(x,y)
    def q4_batch(self,ptr,shape,v,*,after_launch=None):
        rows,n=shape;v=np.ascontiguousarray(v,dtype=np.float32)
        if n%32 or v.ndim!=2 or not 1<=v.shape[0]<=8 or v.shape[1]!=n or self.views.get(ptr,self.alloc.get(ptr))!=rows*(n//32)*18:raise ValueError("Q4 burst geometry")
        if self.burst_scratch is None:raise ValueError("missing Q4 burst scratch")
        x,y=self.burst_scratch;out=np.empty((v.shape[0],rows),np.float32)
        if v.nbytes>self.alloc[x] or out.nbytes>self.alloc[y]:raise ValueError("Q4 burst cap")
        self.check(self.driver.cuMemcpyHtoD_v2(x,v.ctypes.data,v.nbytes));self.h2d+=v.nbytes
        args0=U(ptr),U(x),U(y),I(rows),I(n),I(v.shape[0]);args=(P*6)(*(C.cast(C.byref(a),P) for a in args0))
        self.check(self.driver.cuLaunchKernel(self.bfn,rows,1,1,128,1,1,0,None,args,None))
        try:
            if after_launch is not None:after_launch()
        finally:self.check(self.driver.cuCtxSynchronize())
        self.check(self.driver.cuMemcpyDtoH_v2(out.ctypes.data,y,out.nbytes));self.d2h+=out.nbytes;self.calls+=1;self.burst_calls+=1
        return out
    def close(self):
        if getattr(self,"ctx",None) and self.burst_scratch is not None:
            for ptr in self.burst_scratch:self.free(ptr)
            self.burst_scratch=None
        super().close()
