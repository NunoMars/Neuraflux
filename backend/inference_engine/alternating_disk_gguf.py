"""Read-only alternating aligned buffers, eliminating a full host memcpy.
Only synchronous consumption of borrowed views is permitted, one-ahead prefetch.
"""
import ctypes as C,time
from .packed import DirectFile,ALIGN,align
from .q8_batch_gguf import Q8BatchGGUF
import numpy as np
import math
class AlternatingDirectFile(DirectFile):
    def __init__(self,path,capacity,*,allow_tail=False):
        self.second=None;self.turn=0;self.borrowed_bytes=0;self.copied_bytes=0
        super().__init__(path,capacity,allow_tail=allow_tail)
        try:
            self.second=self.k.VirtualAlloc(None,self.capacity,0x3000,0x04)
            if not self.second or self.second%ALIGN:raise RuntimeError("second buffer allocation/alignment")
        except BaseException:self.close();raise
    def read_slot(self,offset,n,borrow=False):
        if offset<0 or n<=0:raise ValueError("invalid range")
        start=offset//ALIGN*ALIGN;delta=offset-start;size=align(delta+n)
        if size>self.capacity:raise MemoryError("uncached read buffer capacity")
        slot=self.buffer if self.turn%2==0 else self.second;self.turn+=1
        t=time.perf_counter()
        if not self.k.SetFilePointerEx(self.handle,start,None,0):raise C.WinError(C.get_last_error())
        got=C.c_uint32()
        if not self.k.ReadFile(self.handle,slot,size,C.byref(got),None):raise C.WinError(C.get_last_error())
        if got.value!=size and not (self.allow_tail and start+size>self.file_size and got.value>=delta+n and start+got.value==self.file_size):raise IOError("short uncached read")
        self.os_bytes+=got.value;self.calls+=1;self.read_s+=time.perf_counter()-t
        if borrow:
            self.borrowed_bytes+=n
            a=np.ctypeslib.as_array((C.c_uint8*n).from_address(slot+delta));a.flags.writeable=False;return a
        self.copied_bytes+=n
        return C.string_at(slot+delta,n)
    def read(self,offset,n):return self.read_slot(offset,n,False)
    def close(self):
        if self.second:self.k.VirtualFree(self.second,0,0x8000);self.second=None
        super().close()

class AlternatingQ8GGUF(Q8BatchGGUF):
    def __init__(self,*args,borrow=True,**kwargs):
        self.borrow=borrow
        if not kwargs.get("direct") or not kwargs.get("prefetch") or not kwargs.get("stream_gpu"):raise ValueError("requires direct prefetch GPU synchronous streaming")
        super().__init__(*args,**kwargs)
        try:
            old=self.direct_reader
            cap=old.capacity
            if 2*cap>self.borrow_work_reservation:raise MemoryError('aligned buffer reservation')
            old.close()
            self.direct_reader=AlternatingDirectFile(self.root,cap,allow_tail=True)
        except BaseException:self.close();raise
    def _plan(self,ram_budget,gpu_budget,extra_work):
        largest=max(r["bytes"] for r in self.manifest["tensors"].values())
        self.borrow_work_reservation=max(extra_work,2*align(largest+ALIGN))
        return super()._plan(ram_budget,gpu_budget,self.borrow_work_reservation)
    def _load_raw(self,key,row=None,*,mapped=False):
        if self.borrow and mapped and self.direct_reader is not None and key!="embed" and row is None:
            r=self.manifest["tensors"][key]
            if len(r["shape"])==2 and isinstance(self.direct_reader,AlternatingDirectFile):
                a=self.direct_reader.read_slot(r["offset"],r["bytes"],True)
                return a.view(np.dtype(r["dtype"])).reshape(tuple(r["encoded_shape"]))
        return super()._load_raw(key,row,mapped=mapped)
