"""Row-packed warp/subwarp matvec: fewer blocks, coalesced nibble loads,
warp shuffles instead of block shared reductions. No weight reordering.
"""
import ctypes as C
import numpy as np
from .cuda import Cuda,P,U,I,KERNEL
from .quant_cuda import QuantCuda,QKERNEL
from .quant import STRIDE,BLOCKS

WARP=b"""
extern "C" __global__ void nv_warp(const unsigned char*w,const float*x,float*y,int rows,int n,int kind) {
    int width=kind==4?16:32;
    int lane=threadIdx.x%width;
    int r=blockIdx.x*(blockDim.x/width)+threadIdx.x/width;
    float sum=0.f;
    if(r<rows) {
        if(kind==4) {
            const unsigned char*p=w+(long long)r*(n/32)*18;
            for(int b=0;b<n/32;b++) {
                float d=lane==0?scale16(p):0.f;
                d=__shfl_sync(__activemask(),d,0,16);
                unsigned v=p[2+lane];int j=b*32+lane;
                sum+=d*((int)(v&15)-8)*x[j]+d*((int)(v>>4)-8)*x[j+16];
                p+=18;
            }
        } else if(kind==8) {
            const unsigned char*p=w+(long long)r*(n/32)*34;
            for(int b=0;b<n/32;b++) {
                float d=lane==0?scale16(p):0.f;
                d=__shfl_sync(__activemask(),d,0);
                sum+=d*(float)((const signed char*)(p+2))[lane]*x[b*32+lane];
                p+=34;
            }
        } else if(kind==6) {
            const unsigned char*p=w+(long long)r*(n/256)*210;
            for(int b=0;b<n/256;b++) {
                float d=lane==0?scale16(p+208):0.f;
                d=__shfl_sync(__activemask(),d,0);
                for(int half=0;half<2;half++) {
                    unsigned hi=p[128+half*32+lane];
                    #pragma unroll
                    for(int g=0;g<4;g++) {
                        unsigned lo=p[half*64+(g%2)*32+lane];
                        lo=g<2?lo&15:lo>>4;
                        int q=(int)(lo+(((hi>>(2*g))&3)<<4))-32;
                        int j=half*128+g*32+lane;
                        sum+=d*(float)((const signed char*)(p+192))[j/16]*(float)q*x[b*256+j];
                    }
                }
                p+=210;
            }
        } else {
            const unsigned char*p=w+2*(long long)r*n;
            for(int j=lane;j<n;j+=32)sum+=scale16(p+2*j)*x[j];
        }
    }
    for(int k=width/2;k>0;k/=2)sum+=__shfl_down_sync(0xffffffff,sum,k,width);
    if(lane==0&&r<rows)y[r]=sum;
}
"""


class WarpCuda(QuantCuda):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.wfn=P()
        try:self.check(self.driver.cuModuleGetFunction(C.byref(self.wfn),self.module,b"nv_warp"))
        except BaseException:self.close();raise
    def _compile(self):return Cuda._compile(self,KERNEL+QKERNEL+WARP)
    def quant_matvec(self,ptr,shape,v,kind):
        rows,n=shape;v=np.ascontiguousarray(v,dtype=np.float32)
        block=1 if kind=="f16" else BLOCKS[kind]
        stride=2 if kind=="f16" else STRIDE[kind]
        if n%block or v.shape!=(n,) or self.views.get(ptr,self.alloc.get(ptr))!=rows*(n//block)*stride:
            raise ValueError("warp shape mismatch")
        if self.scratch is None:raise ValueError("scratch not prepared")
        x,y=self.scratch;out=np.empty(rows,np.float32)
        if v.nbytes>self.alloc[x] or out.nbytes>self.alloc[y]:raise ValueError("warp scratch cap")
        self.check(self.driver.cuMemcpyHtoD_v2(x,v.ctypes.data,v.nbytes));self.h2d+=v.nbytes
        p,xp,yp,rr,nn,kk=U(ptr),U(x),U(y),I(rows),I(n),I({"q4_0":4,"q8_0":8,"q6_k":6,"f16":16}[kind])
        args=(P*6)(*(C.cast(C.byref(a),P) for a in (p,xp,yp,rr,nn,kk)))
        rpb=8 if kind=="q4_0" else 4
        self.check(self.driver.cuLaunchKernel(self.wfn,(rows+rpb-1)//rpb,1,1,128,1,1,0,None,args,None))
        self.check(self.driver.cuCtxSynchronize())
        self.check(self.driver.cuMemcpyDtoH_v2(out.ctypes.data,y,out.nbytes))
        self.d2h+=out.nbytes;self.calls+=1
        return out



