"""Original aligned Q4 code plane + scale plane repack, same byte count.
Only resident graph Q4 weights change layout; Q6/FP16/Q8 use prior kernels.
"""
import numpy as np
from .cuda import Cuda,KERNEL
from .native_half_cuda import NativeHalfGraphCuda,QFAST
from .warp_cuda import WARP
from .graph_cuda import GRAPH_SOURCE

OLD=b"""
            const unsigned char*p=w+(long long)r*(n/32)*18;
            for(int b=0;b<n/32;b++) {
                float d=lane==0?scale16(p):0.f;
                d=__shfl_sync(__activemask(),d,0,16);
                unsigned v=p[2+lane];int j=b*32+lane;
                sum+=d*((int)(v&15)-8)*x[j]+d*((int)(v>>4)-8)*x[j+16];
                p+=18;
            }
"""
NEW=b"""
            int blocks=n/32;
            const unsigned char*p=w+(long long)r*blocks*16;
            const unsigned char*s=w+(long long)rows*blocks*16+(long long)r*blocks*2;
            for(int b=0;b<blocks;b++) {
                float d=lane==0?scale16(s):0.f;
                d=__shfl_sync(__activemask(),d,0,16);
                unsigned v=p[lane];int j=b*32+lane;
                sum+=d*((int)(v&15)-8)*x[j]+d*((int)(v>>4)-8)*x[j+16];
                p+=16;s+=2;
            }
"""
if OLD not in WARP:raise RuntimeError("warp source layout changed")
WPACK=WARP.replace(OLD,NEW)

class AlignedQ4GraphCuda(NativeHalfGraphCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QFAST+WPACK+GRAPH_SOURCE)
    def upload(self,w):
        w=np.asarray(w)
        if w.dtype==np.uint8 and w.ndim==3 and w.shape[-1]==18:
            # One encoded-size allocation; no full float expansion.
            b=np.empty(w.nbytes,np.uint8);n=w.shape[0]*w.shape[1]*16
            b[:n].reshape(*w.shape[:2],16)[:]=w[...,2:]
            b[n:].reshape(*w.shape[:2],2)[:]=w[...,:2]
            return super().upload(b)
        return super().upload(w)
