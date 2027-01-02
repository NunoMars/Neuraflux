"""Experimental exact decode weight DMA. Two explicitly budgeted GPU slots.
Only prefetch the immediately next disk matrix if its existing IO future is ready.
CPU prefill and numerical CUDA kernels are untouched. Context sync joins DMA and
compute before either borrowed disk slot can be reused by a subsequent operation.
"""
import ctypes as C
import numpy as np
from .cuda import P,U,Z,I
from .quant_cuda import QuantCuda
from .general_pinned_borrowed_gguf import GeneralPinnedBorrowedGGUF

class AsyncQuantCuda(QuantCuda):
    def __init__(self,*args,**kwargs):
        self.copy_stream=P()
        super().__init__(*args,**kwargs)
        try:
            for name,types in {"cuStreamCreate":[C.POINTER(P),C.c_uint],"cuStreamSynchronize":[P],"cuStreamDestroy_v2":[P],"cuMemcpyHtoDAsync_v2":[U,P,Z,P]}.items():
                f=getattr(self.driver,name);f.argtypes=types;f.restype=I
            self.check(self.driver.cuStreamCreate(C.byref(self.copy_stream),1)) # nonblocking versus legacy stream
        except BaseException:self.close();raise
    def upload_pinned_async(self,ptr,a,pinned_ranges):
        if not isinstance(a,np.ndarray) or not a.flags.c_contiguous or a.dtype not in (np.dtype("uint8"),np.dtype("float16"),np.dtype("float32")) or ptr not in self.alloc or not 0<a.nbytes<=self.alloc[ptr]:raise ValueError("async staged payload")
        lo=a.ctypes.data;hi=lo+a.nbytes
        if not any(start<=lo and hi<=end for start,end in pinned_ranges):raise ValueError("async source not within registered pinned memory")
        self.check(self.driver.cuMemcpyHtoDAsync_v2(ptr,lo,a.nbytes,self.copy_stream));self.h2d+=a.nbytes;self.views[ptr]=a.nbytes
    def close(self):
        if self.copy_stream:
            self.check(self.driver.cuStreamSynchronize(self.copy_stream));self.check(self.driver.cuStreamDestroy_v2(self.copy_stream));self.copy_stream=P()
        super().close()

class AsyncElasticGGUF(GeneralPinnedBorrowedGGUF):
    def __init__(self,*args,**kwargs):
        self.enable_async=True;self._decode_active=False;self._prepared=None;self._borrowed_ref=None;self.async_attempts=0;self.async_completed=0;self.async_bytes=0
        super().__init__(*args,elastic=True,elastic_slots=2,**kwargs)
        try:
            if not isinstance(self.gpu,AsyncQuantCuda) or self.stream_ptr2 is None:raise ValueError("two GPU staging slots required")
            keys=list(self.cfg.shapes());self._next=dict(zip(keys,keys[1:]))
        except BaseException:self.close();raise
    def _bounded_decode(self,fn,*args):
        if self._prepared is not None or self._borrowed_ref is not None:raise RuntimeError("stale async slot")
        self._decode_active=True
        try:
            out=fn(*args)
            if self._prepared is not None:raise RuntimeError("async matrix not consumed")
            return out
        finally:self._decode_active=False
    def step(self,token):return self._bounded_decode(super().step,token)
    def batch_step(self,tokens):return self._bounded_decode(super().batch_step,tokens)
    def _prefetch_next(self,key,using):
        if not self.enable_async:return
        nxt=self._next.get(key)
        if not nxt or nxt in self.device or self.plan.tiers[nxt]!="disk" or len(self.cfg.shapes()[nxt])!=2:return
        self.async_attempts+=1
        if not self.borrow or not self.pinned or not self.queue or self.queue[0]!=(nxt,None) or self.future is None or not self.future.done():return
        if self._prepared is not None:raise RuntimeError("async prefetch overwrite")
        a=self._load_encoded(nxt,mapped=True);self.read_bytes+=a.nbytes;self.disk_reads+=1
        dst=self.stream_ptr if using==self.stream_ptr2 else self.stream_ptr2
        bounds=[(p,p+self.direct_reader.capacity) for p in self.pinned]
        self._borrowed_ref=a
        self.gpu.upload_pinned_async(dst,a,bounds)
        self._prepared=(nxt,dst);self.stream_ops+=1;self.stream_bytes+=a.nbytes;self.async_completed+=1;self.async_bytes+=a.nbytes
    def _stage_matrix(self,key):
        ptr=self.device.get(key)
        if self._prepared is not None:
            expected,ptr=self._prepared
            if expected!=key:raise RuntimeError("async matrix order mismatch")
            self._prepared=None
        elif ptr is None:
            if key in self.ram:a=self.ram[key]
            else:a=self._load_encoded(key,mapped=True);self.read_bytes+=a.nbytes;self.disk_reads+=1
            ptr=self.stream_ptr;self.gpu.upload_into(ptr,a);self.stream_ops+=1;self.stream_bytes+=a.nbytes
        return ptr
    def mv(self,key,v):
        if not self._decode_active:return super().mv(key,v)
        typ=self.manifest["tensors"][key]["kind"];shape=self.cfg.shapes()[key];ptr=self._stage_matrix(key)
        self.gpu_ops+=1
        if typ=="f32":return self.gpu.matvec(ptr,shape,v)
        result=self.gpu.quant_matvec(ptr,shape,v,typ,after_launch=lambda:self._prefetch_next(key,ptr));self._borrowed_ref=None;return result
    def batch_mv(self,key,rows):
        if not self._decode_active:return super().batch_mv(key,rows)
        typ=self.manifest["tensors"][key]["kind"];shape=self.cfg.shapes()[key];ptr=self._stage_matrix(key);self.gpu_ops+=len(rows)
        if typ=="f32":return np.array([self.gpu.matvec(ptr,shape,row) for row in rows])
        result=[]
        for i,row in enumerate(rows):
            action=(lambda:self._prefetch_next(key,ptr)) if i==len(rows)-1 else None
            result.append(self.gpu.quant_matvec(ptr,shape,row,typ,after_launch=action))
        self._borrowed_ref=None
        return np.array(result)
    def close(self):
        if getattr(self,"_borrowed_ref",None) is not None:
            self.gpu.check(self.gpu.driver.cuCtxSynchronize());self._borrowed_ref=None
        self._prepared=None
        super().close()
