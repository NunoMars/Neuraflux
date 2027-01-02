"""Bounded direct registration of existing RAM weights; no new model copies."""
from .tree_verification import TreeDualQ4GGUF
from .elastic_async_decode import AsyncElasticGGUF
import numpy as np

class PinnedRamMixin:
    def __init__(self,*args,**kwargs):
        self.ram_pins={};self.ram_pin_bytes=0;self.ram_pin_async=False
        self.ram_async_completed=0;self.ram_async_bytes=0
        self._ram_pin_rows=1
        super().__init__(*args,**kwargs)
    def enable_ram_pin(self,cap):
        if type(cap) is not int or not 0<cap<=3*2**30 or self.ram_pins or not self.pinned:raise ValueError("RAM pin cap or state")
        from .standalone import available_ram
        if available_ram()<5*2**30:raise MemoryError("RAM pin physical reserve")
        keys=sorted((k for k,a in self.ram.items() if isinstance(a,np.ndarray) and a.flags.c_contiguous and a.dtype==np.uint8 and len(self.cfg.shapes()[k])==2 and k!="embed"),key=lambda k:(-self.ram[k].nbytes,k))
        try:
            for k in keys:
                a=self.ram[k]
                if self.ram_pin_bytes+a.nbytes>cap:continue
                if available_ram()<5*2**30:raise MemoryError("RAM pin physical reserve")
                self.gpu.check(self.gpu.driver.cuMemHostRegister_v2(a.ctypes.data,a.nbytes,0))
                self.ram_pins[k]=(a.ctypes.data,a.ctypes.data+a.nbytes);self.ram_pin_bytes+=a.nbytes
            if not self.ram_pins:raise MemoryError("RAM pin selection empty")
        except BaseException:self.disable_ram_pin();raise
    def disable_ram_pin(self):
        if self.ram_pins:
            self.gpu.check(self.gpu.driver.cuCtxSynchronize())
            for lo,_ in reversed(tuple(self.ram_pins.values())):self.gpu.check(self.gpu.driver.cuMemHostUnregister(lo))
        self.ram_pins={};self.ram_pin_bytes=0;self.ram_pin_async=False
    def _prefetch_next(self,key,using):
        nxt=self._next.get(key)
        # Native Q4 CPU routing owns one-position RAM matrices. Multi-position
        # tree verification uses GPU kernels for the same matrices. Never stage
        # a CPU-owned single-position matrix into the shared GPU slot.
        if self._ram_pin_rows==1 and getattr(self,'cpu_enabled',False) and nxt in getattr(self,'cpu_keys',()):
            return super()._prefetch_next(key,using)
        if not (self.ram_pin_async and self.enable_async and nxt in self.ram_pins and nxt not in self.device):
            return super()._prefetch_next(key,using)
        if self._prepared is not None:raise RuntimeError("RAM async overwrite")
        a=self.ram[nxt];dst=self.stream_ptr if using==self.stream_ptr2 else self.stream_ptr2
        self._borrowed_ref=a
        self.gpu.upload_pinned_async(dst,a,[self.ram_pins[nxt]])
        self._prepared=(nxt,dst);self.stream_ops+=1;self.stream_bytes+=a.nbytes
        self.async_completed+=1;self.async_bytes+=a.nbytes
        self.ram_async_completed+=1;self.ram_async_bytes+=a.nbytes
    def step(self,token):
        self._ram_pin_rows=1
        return super().step(token)
    def batch_step(self,tokens):
        self._ram_pin_rows=len(tokens)
        try:return super().batch_step(tokens)
        finally:self._ram_pin_rows=1
    def verify_tree(self,anchor,children):
        children=list(children);self._ram_pin_rows=1+len(children)
        try:return super().verify_tree(anchor,children)
        finally:self._ram_pin_rows=1
    def close(self):
        try:self.disable_ram_pin()
        finally:super().close()

class PinnedRamTreeGGUF(PinnedRamMixin,TreeDualQ4GGUF):pass
class PinnedRamAsyncGGUF(PinnedRamMixin,AsyncElasticGGUF):pass

