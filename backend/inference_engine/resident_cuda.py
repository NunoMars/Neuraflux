"""Neuraflux experimental GPU-resident forward for direct dense GGUF.
Row-packed immutable quant weights, KV and all intermediate vectors on device.
One input embedding upload and one logits download per causal step.
"""
import ctypes as C
from pathlib import Path
import numpy as np
from .cuda import Cuda, P, U, I, KERNEL
from .quant_cuda import QKERNEL
from .warp_cuda import WarpCuda, WARP
from .gguf_direct import describe
from .quant import decode

F=C.c_float
SOURCE=b"""
extern "C" __global__ void rms(const float*x,const float*w,float*y,int n,float eps){
    __shared__ float s[128]; int t=threadIdx.x;float v=0;
    for(int i=t;i<n;i+=128)v+=x[i]*x[i];
    s[t]=v;__syncthreads();
    for(int k=64;k;k/=2){if(t<k)s[t]+=s[t+k];__syncthreads();}
    float a=rsqrtf(s[0]/n+eps);
    for(int i=t;i<n;i+=128)y[i]=x[i]*a*w[i];
}
extern "C" __global__ void rope(float*x,int n,int d,int pos,float theta){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n/2)return;
    float a=pos*powf(theta,-2.0f*(i%(d/2))/d);
    float c=cosf(a),s=sinf(a),u=x[2*i],v=x[2*i+1];
    x[2*i]=u*c-v*s;x[2*i+1]=u*s+v*c;
}
extern "C" __global__ void storekv(const float*k,const float*v,float*kk,float*vv,int n,int pos){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){kk[(long long)pos*n+i]=k[i];vv[(long long)pos*n+i]=v[i];}
}
extern "C" __global__ void attn(const float*q,const float*k,const float*v,float*out,
 int d,int kvh,int groups,int pos){
    extern __shared__ float scores[];
    int h=blockIdx.x,t=threadIdx.x,g=h/groups;
    int total=kvh*d;
    for(int p=t;p<=pos;p+=128){
        float s=0;for(int j=0;j<d;j++)s+=q[h*d+j]*k[(long long)p*total+g*d+j];
        scores[p]=s*rsqrtf((float)d);
    }
    __syncthreads();
    __shared__ float m,z;
    if(t==0){m=scores[0];for(int p=1;p<=pos;p++)m=fmaxf(m,scores[p]);
        z=0;for(int p=0;p<=pos;p++){scores[p]=expf(scores[p]-m);z+=scores[p];}}
    __syncthreads();
    for(int j=t;j<d;j+=128){
        float s=0;for(int p=0;p<=pos;p++)s+=(scores[p]/z)*v[(long long)p*total+g*d+j];
        out[h*d+j]=s;
    }
}
extern "C" __global__ void add(float*x,const float*y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]+=y[i];
}
extern "C" __global__ void swiglu(float*x,const float*y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){float a=x[i];x[i]=(a/(1+expf(-fmaxf(-80.f,fminf(80.f,a)))))*y[i];}
}
"""

class ResidentCuda(WarpCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QKERNEL+WARP+SOURCE)
    def __init__(self,*args,**kwargs):
        self.fns={}
        super().__init__(*args,**kwargs)
        try:
            for name in ("rms","rope","storekv","attn","add","swiglu"):
                fn=P();self.check(self.driver.cuModuleGetFunction(C.byref(fn),self.module,name.encode()))
                self.fns[name]=fn
        except BaseException:self.close();raise
    def launch(self,fn,blocks,*args,shared=0):
        ap=(P*len(args))(*(C.cast(C.byref(x),P) for x in args))
        self.check(self.driver.cuLaunchKernel(fn,blocks,1,1,128,1,1,shared,None,ap,None))
        self.calls+=1
    def mv_device(self,ptr,shape,kind,x,y):
        rows,n=shape
        if kind=="f32":self.launch(self.fn,rows,U(ptr),U(x),U(y),I(n))
        else:
            rpb=8 if kind=="q4_0" else 4
            self.launch(self.wfn,(rows+rpb-1)//rpb,U(ptr),U(x),U(y),I(rows),I(n),I({"q4_0":4,"q8_0":8,"q6_k":6,"f16":16}[kind]))
    def op(self,name,blocks,*args,shared=0):self.launch(self.fns[name],blocks,*args,shared=shared)

class ResidentGGUF:
    """Fail closed if full GPU payload cannot fit; existing hybrid remains separate."""
    def __init__(self,path,*,expected_sha,context,gpu,ram_budget):
        self.cfg,self.manifest=describe(path,expected_sha,context)
        if context>2048:raise ValueError("resident attention context cap is 2048")
        self.gpu=gpu;self.path=Path(path);self.alloc=[];self.weights={};self.pos=0;self.closed=False
        c=self.cfg;d=c.width;f=c.ffn;k=c.kv_heads*c.head_dim
        self.shapes=c.shapes()
        specs=self.manifest["tensors"]
        need=sum(r["bytes"] for key,r in specs.items() if key!="embed")+c.kv_bytes+4*(5*d+2*k+2*f+c.vocab)
        if max(r["bytes"] for r in specs.values())>ram_budget:raise MemoryError("resident host staging cap")
        if need>gpu.driver_admission()["payload_cap"]:raise MemoryError("resident full payload exceeds admission")
        def mk(n):
            p=gpu.malloc(n*4);self.alloc.append(p);return p
        try:
            for key,r in specs.items():
                if key=="embed":continue
                a=np.memmap(self.path,mode="r",offset=r["offset"],dtype=r["dtype"],shape=tuple(r["encoded_shape"]))
                p=gpu.upload(a);self.alloc.append(p);self.weights[key]=p
                del a
            self.v,self.x,self.q,self.a,self.o=[mk(d) for _ in range(5)]
            self.k,self.val=mk(k),mk(k);self.gate,self.up=mk(f),mk(f)
            self.logits=mk(c.vocab)
            self.kk=[mk(c.context*k) for _ in range(c.layers)]
            self.vv=[mk(c.context*k) for _ in range(c.layers)]
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:
            self.closed=True
            for p in reversed(self.alloc):self.gpu.free(p)
            self.alloc=[]
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def reset(self):self.pos=0
    def _mv(self,key,x,y):
        self.gpu.mv_device(self.weights[key],self.shapes[key],self.manifest["tensors"][key]["kind"],x,y)
    def _rms(self,key):
        self.gpu.op("rms",1,U(self.v),U(self.weights[key]),U(self.x),I(self.cfg.width),F(self.cfg.eps))
    def step(self,token):
        c=self.cfg;p=self.pos
        if self.closed or type(token) is not int or not 0<=token<c.vocab or p>=c.context:raise ValueError("invalid causal step")
        r=self.manifest["tensors"]["embed"]
        shape=tuple(r["encoded_shape"]);row_bytes=r["bytes"]//shape[0]
        a=np.memmap(self.path,mode="r",offset=r["offset"]+token*row_bytes,dtype=r["dtype"],shape=(1,*shape[1:]))
        v=np.ascontiguousarray(decode(a,r["kind"])[0],dtype=np.float32)
        self.gpu.upload_into(self.v,v)
        g=self.gpu;d=c.width;k=c.kv_heads*c.head_dim
        for i in range(c.layers):
            b=f"b{i}."
            self._rms(b+"attn_norm")
            self._mv(b+"q",self.x,self.q);self._mv(b+"k",self.x,self.k);self._mv(b+"v",self.x,self.val)
            for ptr,n in ((self.q,d),(self.k,k)):
                g.op("rope",(n//2+127)//128,U(ptr),I(n),I(c.head_dim),I(p),F(c.rope_theta))
            g.op("storekv",(k+127)//128,U(self.k),U(self.val),U(self.kk[i]),U(self.vv[i]),I(k),I(p))
            g.op("attn",c.heads,U(self.q),U(self.kk[i]),U(self.vv[i]),U(self.a),I(c.head_dim),I(c.kv_heads),I(c.heads//c.kv_heads),I(p),shared=(p+1)*4)
            self._mv(b+"o",self.a,self.o);g.op("add",(d+127)//128,U(self.v),U(self.o),I(d))
            self._rms(b+"ffn_norm")
            self._mv(b+"gate",self.x,self.gate);self._mv(b+"up",self.x,self.up)
            g.op("swiglu",(c.ffn+127)//128,U(self.gate),U(self.up),I(c.ffn))
            self._mv(b+"down",self.gate,self.o);g.op("add",(d+127)//128,U(self.v),U(self.o),I(d))
        self._rms("norm");self._mv("head",self.x,self.logits)
        out=np.empty(c.vocab,np.float32)
        g.check(g.driver.cuMemcpyDtoH_v2(out.ctypes.data,self.logits,out.nbytes))
        g.d2h+=out.nbytes
        if not np.all(np.isfinite(out)):raise FloatingPointError("invalid resident logits")
        self.pos+=1
        return out
    def generate(self,prompt,count):
        import time
        if not prompt or type(count) is not int or count<1 or len(prompt)+count-1>self.cfg.context:raise ValueError("invalid generation length")
        self.reset();start=time.perf_counter()
        for token in prompt:logits=self.step(token)
        tokens=[];trace=[]
        for j in range(count):
            trace.append(logits.copy());tokens.append(int(logits.argmax()))
            if j+1<count:logits=self.step(tokens[-1])
        return tokens,np.array(trace),time.perf_counter()-start
