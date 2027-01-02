"""Explicit experimental general-quant GGUF: reuse existing two-slot direct read contract.
Baseline and candidate share exactly the same placement and QuantCuda kernels.
Candidate pins the existing aligned slots and borrows synchronously consumed 2D
matrix arrays; small vectors and embeddings still use owned copies.
"""
import ctypes as C,time,numpy as np
from .gguf_direct import GGUFEngine
from .alternating_disk_gguf import AlternatingDirectFile
from .packed import ALIGN,align
from .cuda import I,P,Z

class GeneralPinnedBorrowedGGUF(GGUFEngine):
    def __init__(self,*args,**kwargs):
        self.pinned=[];self.pinned_bytes=0;self.register_s=0.;self.borrow=False
        if not (kwargs.get('direct') and kwargs.get('prefetch') and kwargs.get('stream_gpu')):raise ValueError('requires direct prefetch GPU synchronous streaming')
        super().__init__(*args,**kwargs)
        try:
            old=self.direct_reader;cap=old.capacity
            if 2*cap>self.borrow_work_reservation:raise MemoryError('aligned slots budget')
            old.close();self.direct_reader=AlternatingDirectFile(self.root,cap,allow_tail=True)
        except BaseException:self.close();raise
    def _plan(self,ram_budget,gpu_budget,extra_work):
        largest=max(r['bytes'] for r in self.manifest['tensors'].values())
        if self._elastic_plan is not None:largest=self._elastic_plan.direct_bytes
        self.borrow_work_reservation=max(extra_work,2*align(largest+ALIGN))
        return super()._plan(ram_budget,gpu_budget,self.borrow_work_reservation)
    def enable_pin(self,cap):
        if self.pinned or self.queue or self.future is not None:raise RuntimeError('invalid pin order')
        r=self.direct_reader
        if type(cap) is not int or 2*r.capacity>cap:raise MemoryError('pin cap')
        g=self.gpu
        for name,types in {'cuMemHostRegister_v2':[P,Z,C.c_uint],'cuMemHostUnregister':[P]}.items():
            f=getattr(g.driver,name);f.argtypes=types;f.restype=I
        t=time.perf_counter()
        try:
            for ptr in (r.buffer,r.second):g.check(g.driver.cuMemHostRegister_v2(ptr,r.capacity,0));self.pinned.append(ptr);self.pinned_bytes+=r.capacity
            self.borrow=True
        except BaseException:self._unpin();raise
        self.register_s=time.perf_counter()-t
    def _unpin(self):
        self.borrow=False
        for ptr in reversed(self.pinned):self.gpu.check(self.gpu.driver.cuMemHostUnregister(ptr))
        self.pinned=[];self.pinned_bytes=0
    def disable_pin(self):
        if self.queue or self.future is not None:raise RuntimeError('read ahead in flight')
        self._unpin()
    def _load_raw(self,key,row=None,*,mapped=False):
        if self.borrow and mapped and key!='embed' and row is None:
            r=self.manifest['tensors'][key]
            if len(r['shape'])==2:
                a=self.direct_reader.read_slot(r['offset'],r['bytes'],True)
                return a.view(np.dtype(r['dtype'])).reshape(tuple(r['encoded_shape']))
        return super()._load_raw(key,row,mapped=mapped)
    def close(self):
        if self.pinned:
            if self.executor:self.executor.shutdown(wait=True,cancel_futures=True);self.executor=None
            self.future=None;self.queue=[];self._unpin()
        super().close()
