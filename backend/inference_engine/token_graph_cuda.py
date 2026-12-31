"""Exact device-resident embedding and GPU greedy reduction.
Separate from the full-logit diagnostic path, no sampling or approximate dot.
"""
import ctypes as C
import time
import numpy as np
from .cuda import Cuda,P,U,I,KERNEL
from .native_half_cuda import QFAST
from .aligned_q4_cuda import AlignedQ4GraphCuda,WPACK
from .graph_cuda import GraphGGUF,GRAPH_SOURCE
from .resident_cuda import ResidentGGUF

TOK=b"""
extern "C" __global__ void embedrow(const unsigned char*w,const int*tok,float*v,int n,int kind){
    int j=blockIdx.x*128+threadIdx.x;
    if(j>=n)return;int t=*tok;
    if(kind==4){
        const unsigned char*p=w+(long long)t*(n/32)*18+(j/32)*18;
        int k=j&31;unsigned q=p[2+(k&15)];q=k<16?q&15:q>>4;
        v[j]=scale16(p)*((int)q-8);
    }else if(kind==8){
        const unsigned char*p=w+(long long)t*(n/32)*34+(j/32)*34;
        v[j]=scale16(p)*(float)((const signed char*)(p+2))[j&31];
    }else if(kind==16)v[j]=scale16(w+((long long)t*n+j)*2);
    else v[j]=((const float*)w)[(long long)t*n+j];
}
extern "C" __global__ void greedy(const float*x,int n,int*out){
    __shared__ float vals[128];__shared__ int ids[128],bad[128];
    int t=threadIdx.x,idx=-1,err=0;float best=-3.402823466e38f;
    for(int i=t;i<n;i+=128){
        float v=x[i];if(!isfinite(v)){err=1;continue;}
        if(idx<0||v>best||(v==best&&i<idx)){best=v;idx=i;}
    }
    vals[t]=best;ids[t]=idx;bad[t]=err;__syncthreads();
    for(int k=64;k;k/=2){
        if(t<k){
            int j=ids[t+k];
            if(j>=0&&(ids[t]<0||vals[t+k]>vals[t]||(vals[t+k]==vals[t]&&j<ids[t]))){vals[t]=vals[t+k];ids[t]=j;}
            bad[t]|=bad[t+k];
        }__syncthreads();
    }
    if(t==0)*out=bad[0]?-1:ids[0];
}
"""
class TokenGraphCuda(AlignedQ4GraphCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QFAST+WPACK+GRAPH_SOURCE+TOK)
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        try:
            for name in ("embedrow","greedy"):
                fn=P();self.check(self.driver.cuModuleGetFunction(C.byref(fn),self.module,name.encode()));self.fns[name]=fn
        except BaseException:self.close();raise

class TokenGraphGGUF(GraphGGUF):
    def __init__(self,path,**kwargs):
        ResidentGGUF.__init__(self,path,**kwargs)
        try:
            r=self.manifest["tensors"]["embed"];g=self.gpu
            self.embedkind={"q4_0":4,"q8_0":8,"f16":16,"f32":32}[r["kind"]]
            if r["bytes"]+12>g.driver_admission()["payload_cap"]:raise MemoryError("embedding/token graph admission")
            a=np.memmap(self.path,mode="r",offset=r["offset"],dtype=r["dtype"],shape=tuple(r["encoded_shape"]))
            # Base embedding row encoding is original GGUF, not aligned Q4.
            self.embedding=Cuda.upload(g,a);self.alloc.append(self.embedding);del a
            self.position=g.malloc(4);self.alloc.append(self.position)
            self.token=g.malloc(4);self.alloc.append(self.token)
            self.outtoken=g.malloc(4);self.alloc.append(self.outtoken)
            g.capture(self._forward)
        except BaseException:self.close();raise
    def _forward(self):
        c=self.cfg;g=self.gpu
        g.op("embedrow",(c.width+127)//128,U(self.embedding),U(self.token),U(self.v),I(c.width),I(self.embedkind))
        GraphGGUF._forward(self)
        g.op("greedy",1,U(self.logits),I(c.vocab),U(self.outtoken))
    def _launch_token(self,token,debug=False):
        c=self.cfg;p=self.pos
        if self.closed or type(token) is not int or not 0<=token<c.vocab or p>=c.context:raise ValueError("invalid causal step")
        g=self.gpu;pos=I(p);tok=I(token)
        g.check(g.driver.cuMemcpyHtoD_v2(self.position,C.byref(pos),4))
        g.check(g.driver.cuMemcpyHtoD_v2(self.token,C.byref(tok),4));g.h2d+=8
        g.check(g.driver.cuGraphLaunch(g.exec,g.stream));g.check(g.driver.cuStreamSynchronize(g.stream))
        out=I();g.check(g.driver.cuMemcpyDtoH_v2(C.byref(out),self.outtoken,4));g.d2h+=4
        if not 0<=out.value<c.vocab:raise FloatingPointError("invalid GPU logits/reduction")
        self.pos+=1
        if debug:
            lg=np.empty(c.vocab,np.float32);g.check(g.driver.cuMemcpyDtoH_v2(lg.ctypes.data,self.logits,lg.nbytes));g.d2h+=lg.nbytes
            if int(lg.argmax())!=out.value:raise RuntimeError("GPU greedy mismatch")
            return lg
        return out.value
    def step(self,token):return self._launch_token(token,debug=True)
    def step_token(self,token):return self._launch_token(token)
    def generate_tokens(self,prompt,count):
        if not prompt or type(count) is not int or count<1 or len(prompt)+count-1>self.cfg.context:raise ValueError("invalid generation length")
        self.reset();start=time.perf_counter()
        for token in prompt:pred=self._launch_token(token)
        tokens=[]
        for j in range(count):
            tokens.append(pred)
            if j+1<count:pred=self._launch_token(pred)
        return tokens,time.perf_counter()-start
