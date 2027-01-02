"""Exact 4/8-position Q4 dispatch; retain 4 for tails and all unqualified geometries."""
import numpy as np
from .q4_burst_cuda import Q4BurstCuda,SOURCE as S4
from .q4_burst8_cuda import Q4Burst8Cuda,SOURCE as S8
from .cuda import Cuda,KERNEL,P
from .quant_cuda import QKERNEL
from .elastic_async_decode import AsyncElasticGGUF
from .gguf import parse
from .gguf_direct import describe_header
class Q4ElasticBurstCuda(Q4Burst8Cuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QKERNEL+S8+S4.replace(b'nv_q4burst',b'nv_q4burst4'))
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        try:
            self.fn8=self.bfn;self.fn4=P()
            import ctypes as C
            self.check(self.driver.cuModuleGetFunction(C.byref(self.fn4),self.module,b'nv_q4burst4'))
        except BaseException:self.close();raise
    def q4_positions(self,p,shape,x,width,*,after_launch=None):
        self.bfn=self.fn4 if width==4 else self.fn8
        if width==4:return Q4BurstCuda.q4_batch(self,p,shape,x,after_launch=after_launch)
        return self.q4_batch(p,shape,x,after_launch=after_launch)
class Q4ElasticBurstGGUF(AsyncElasticGGUF):
    qualified_shapes=frozenset(((7168,7168),(1024,7168),(20480,7168),(7168,20480)))
    def __init__(self,path,*,expected_sha,context,gpu,gpu_budget,**kwargs):
        self.burst_enabled=True;self.wide_enabled=True;self.burst_calls=0;self.wide_calls=0
        if not isinstance(gpu,Q4ElasticBurstCuda):raise ValueError("elastic burst CUDA required")
        cfg,_=describe_header(parse(path),context)
        n=max(cfg.width,cfg.ffn);m=max(cfg.width,cfg.ffn,cfg.vocab);self.burst_scratch_bytes=32*(n+m)
        if gpu_budget<=self.burst_scratch_bytes:raise MemoryError("burst scratch reserve")
        super().__init__(path,expected_sha=expected_sha,context=context,gpu=gpu,gpu_budget=gpu_budget-self.burst_scratch_bytes,**kwargs)
        try:
            if (n,m)!=(max(self.cfg.width,self.cfg.ffn),max(self.cfg.width,self.cfg.ffn,self.cfg.vocab)):raise ValueError("changed verified shape")
            gpu.prepare_burst(n,m)
            if gpu.used>gpu_budget:raise MemoryError("actual GPU payload exceeds burst budget")
        except BaseException:self.close();raise
    def batch_mv(self,key,rows):
        typ=self.manifest["tensors"][key]["kind"];shape=self.cfg.shapes()[key]
        if not self.burst_enabled or typ!="q4_0" or len(rows)<2:return super().batch_mv(key,rows)
        ptr=self._stage_matrix(key);self.gpu_ops+=len(rows);out=[];i=0
        while i<len(rows):
            width=8 if self.wide_enabled and tuple(shape) in self.qualified_shapes and len(rows)-i>=8 else 4
            hook=(lambda:self._prefetch_next(key,ptr)) if self._decode_active and i+width>=len(rows) else None
            out.append(self.gpu.q4_positions(ptr,shape,rows[i:i+width],width,after_launch=hook))
            self.burst_calls+=1;self.wide_calls+=int(width==8);i+=width
        self._borrowed_ref=None
        return np.concatenate(out,axis=0)
