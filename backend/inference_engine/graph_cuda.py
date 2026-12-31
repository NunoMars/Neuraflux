"""CUDA graph decoder experiment. Capture a fixed forward DAG; position is a
device scalar updated before each launch. No speculative/reordered output."""
import ctypes as C
import numpy as np
from .cuda import Cuda,P,U,I,KERNEL
from .quant_cuda import QKERNEL
from .warp_cuda import WARP
from .resident_cuda import ResidentCuda,ResidentGGUF,SOURCE,F
from .quant import decode

# Compile separate position-aware kernels; all other arithmetic unchanged.
GRAPH_SOURCE=SOURCE.replace(
 b"int n,int d,int pos,float theta){",
 b"int n,int d,const int*position,float theta){int pos=*position;").replace(
 b"int n,int pos){",
 b"int n,const int*position){int pos=*position;").replace(
 b"int d,int kvh,int groups,int pos){",
 b"int d,int kvh,int groups,const int*position){int pos=*position;")

class GraphCuda(ResidentCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QKERNEL+WARP+GRAPH_SOURCE)
    def __init__(self,*args,**kwargs):
        self.stream=P();self.graph=P();self.exec=P()
        super().__init__(*args,**kwargs)
        try:
            for name,args in {
                "cuStreamCreate":[C.POINTER(P),C.c_uint],
                "cuStreamDestroy_v2":[P],
                "cuStreamBeginCapture_v2":[P,I],
                "cuStreamEndCapture":[P,C.POINTER(P)],
                "cuStreamSynchronize":[P],
                "cuGraphInstantiateWithFlags":[C.POINTER(P),P,U],
                "cuGraphLaunch":[P,P],
                "cuGraphDestroy":[P],"cuGraphExecDestroy":[P],
            }.items():
                f=getattr(self.driver,name);f.argtypes=args;f.restype=I
            self.check(self.driver.cuStreamCreate(C.byref(self.stream),1))
        except BaseException:self.close();raise
    def launch(self,fn,blocks,*args,shared=0):
        ap=(P*len(args))(*(C.cast(C.byref(x),P) for x in args))
        self.check(self.driver.cuLaunchKernel(fn,blocks,1,1,128,1,1,shared,self.stream,ap,None))
        self.calls+=1
    def capture(self,fn):
        self.check(self.driver.cuStreamBeginCapture_v2(self.stream,0))
        try:fn()
        except BaseException:
            self.driver.cuStreamEndCapture(self.stream,C.byref(self.graph))
            raise
        self.check(self.driver.cuStreamEndCapture(self.stream,C.byref(self.graph)))
        self.check(self.driver.cuGraphInstantiateWithFlags(C.byref(self.exec),self.graph,0))
    def close_graph(self):
        if self.exec:self.check(self.driver.cuGraphExecDestroy(self.exec));self.exec=P()
        if self.graph:self.check(self.driver.cuGraphDestroy(self.graph));self.graph=P()
    def close(self):
        if getattr(self,"ctx",None) and self.stream:
            self.close_graph()
            self.check(self.driver.cuStreamDestroy_v2(self.stream));self.stream=P()
        super().close()

class GraphGGUF(ResidentGGUF):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        try:
            self.position=self.gpu.malloc(4);self.alloc.append(self.position)
            self.gpu.capture(self._forward)
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:self.gpu.close_graph()
        super().close()
    def _same_input_mv(self,x,*pairs):
        for key,y in pairs:self._mv(key,x,y)
    def _position_step(self,i,pos):
        c=self.cfg;g=self.gpu;d=c.width;k=c.kv_heads*c.head_dim
        for ptr,n in ((self.q,d),(self.k,k)):
            g.op("rope",(n//2+127)//128,U(ptr),I(n),I(c.head_dim),pos,F(c.rope_theta))
        g.op("storekv",(k+127)//128,U(self.k),U(self.val),U(self.kk[i]),U(self.vv[i]),I(k),pos)
    def _forward(self):
        c=self.cfg;g=self.gpu;d=c.width;k=c.kv_heads*c.head_dim;pos=U(self.position)
        for i in range(c.layers):
            b=f"b{i}."
            self._rms(b+"attn_norm")
            self._same_input_mv(self.x,(b+"q",self.q),(b+"k",self.k),(b+"v",self.val))
            self._position_step(i,pos)
            g.op("attn",c.heads,U(self.q),U(self.kk[i]),U(self.vv[i]),U(self.a),I(c.head_dim),I(c.kv_heads),I(c.heads//c.kv_heads),pos,shared=c.context*4)
            self._mv(b+"o",self.a,self.o);g.op("add",(d+127)//128,U(self.v),U(self.o),I(d))
            self._rms(b+"ffn_norm")
            self._same_input_mv(self.x,(b+"gate",self.gate),(b+"up",self.up))
            g.op("swiglu",(c.ffn+127)//128,U(self.gate),U(self.up),I(c.ffn))
            self._mv(b+"down",self.gate,self.o);g.op("add",(d+127)//128,U(self.v),U(self.o),I(d))
        self._rms("norm");self._mv("head",self.x,self.logits)
    def step(self,token):
        c=self.cfg;p=self.pos
        if self.closed or type(token) is not int or not 0<=token<c.vocab or p>=c.context:raise ValueError("invalid causal step")
        r=self.manifest["tensors"]["embed"];shape=tuple(r["encoded_shape"]);row_bytes=r["bytes"]//shape[0]
        a=np.memmap(self.path,mode="r",offset=r["offset"]+token*row_bytes,dtype=r["dtype"],shape=(1,*shape[1:]))
        v=np.ascontiguousarray(decode(a,r["kind"])[0],dtype=np.float32)
        g=self.gpu;g.upload_into(self.v,v)
        pos=I(p);g.check(g.driver.cuMemcpyHtoD_v2(self.position,C.byref(pos),4));g.h2d+=4
        g.check(g.driver.cuGraphLaunch(g.exec,g.stream))
        g.check(g.driver.cuStreamSynchronize(g.stream))
        out=np.empty(c.vocab,np.float32)
        g.check(g.driver.cuMemcpyDtoH_v2(out.ctypes.data,self.logits,out.nbytes));g.d2h+=out.nbytes
        if not np.all(np.isfinite(out)):raise FloatingPointError("invalid graph logits")
        self.pos+=1
        return out
