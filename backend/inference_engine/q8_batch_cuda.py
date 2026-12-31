"""Single kernel for 1--4 independent Q8 matvecs, reusing each encoded row."""
import ctypes as C
import numpy as np
from .cuda import Cuda,KERNEL,P,U,I
from .quant_cuda import QKERNEL
from .warp_cuda import WarpCuda,WARP
SOURCE=b"""
extern "C" __global__ void q8_batch(const unsigned char*w,const float*x,float*y,int rows,int n,int count){
    int lane=threadIdx.x%32,r=blockIdx.x*4+threadIdx.x/32;
    float sum[4]={0.f,0.f,0.f,0.f};
    if(r<rows){
        const unsigned char*p=w+(long long)r*(n/32)*34;
        for(int b=0;b<n/32;b++){
            float d=lane==0?scale16(p):0.f;
            d=__shfl_sync(__activemask(),d,0);
            float weight=d*(float)((const signed char*)(p+2))[lane];
            #pragma unroll
            for(int j=0;j<4;j++)if(j<count)sum[j]+=weight*x[(long long)j*n+b*32+lane];
            p+=34;
        }
    }
    #pragma unroll
    for(int j=0;j<4;j++)if(j<count){
        for(int k=16;k>0;k/=2)sum[j]+=__shfl_down_sync(0xffffffff,sum[j],k,32);
        if(lane==0&&r<rows)y[(long long)j*rows+r]=sum[j];
    }
}
"""
class Q8BatchCuda(WarpCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QKERNEL+WARP+SOURCE)
    def __init__(self,*args,**kwargs):
        self.batch_scratch=None
        super().__init__(*args,**kwargs)
        try:
            self.bfn=P();self.check(self.driver.cuModuleGetFunction(C.byref(self.bfn),self.module,b"q8_batch"))
        except BaseException:self.close();raise
    def prepare_batch(self,max_in,max_out):
        if self.batch_scratch is not None:raise ValueError("already prepared")
        x=self.malloc(16*max_in)
        try:y=self.malloc(16*max_out)
        except BaseException:self.free(x);raise
        self.batch_scratch=(x,y)
    def quant_batch(self,ptr,shape,v):
        rows,n=shape;v=np.ascontiguousarray(v,dtype=np.float32)
        if n%32 or v.ndim!=2 or not 1<=v.shape[0]<=4 or v.shape[1]!=n or self.views.get(ptr,self.alloc.get(ptr))!=rows*(n//32)*34:raise ValueError("batch geometry")
        if self.batch_scratch is None:raise ValueError("batch buffers")
        x,y=self.batch_scratch;out=np.empty((v.shape[0],rows),np.float32)
        if v.nbytes>self.alloc[x] or out.nbytes>self.alloc[y]:raise ValueError("batch cap")
        self.check(self.driver.cuMemcpyHtoD_v2(x,v.ctypes.data,v.nbytes));self.h2d+=v.nbytes
        args0=(U(ptr),U(x),U(y),I(rows),I(n),I(v.shape[0]))
        args=(P*6)(*(C.cast(C.byref(a),P) for a in args0))
        self.check(self.driver.cuLaunchKernel(self.bfn,(rows+3)//4,1,1,128,1,1,0,None,args,None))
        self.check(self.driver.cuCtxSynchronize())
        self.check(self.driver.cuMemcpyDtoH_v2(out.ctypes.data,y,out.nbytes));self.d2h+=out.nbytes;self.calls+=1
        return out
    def close(self):
        if getattr(self,"ctx",None) and self.batch_scratch is not None:
            for ptr in self.batch_scratch:self.free(ptr)
            self.batch_scratch=None
        super().close()
