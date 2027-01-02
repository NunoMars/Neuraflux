"""Exact dual physical NVMe Q4 stream. Sealed tail pack, no model mutation.
Both halves read concurrently, uploaded into same unchanged encoded GPU layout.
"""
import ctypes as C,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .q4_exact_hybrid import ExactQ4HybridGGUF
from .q4_elastic_burst import Q4ElasticBurstCuda
from .dual_nvme_gguf import SplitWeight,verify_open_stripe_pack,_regular_path,_unique_object
from .split_upload import upload_split
from .alternating_disk_gguf import AlternatingDirectFile
from .packed import ALIGN,align
from .cuda import U,P,Z,I
MIRROR_RESERVE=128*1024**2
def q4_selection(manifest,tiers,cap):
    ts=manifest["tensors"]
    keys=sorted((k for k,r in ts.items() if tiers[k]=="disk" and k!="embed" and r["kind"]=="q4_0" and len(r["shape"])==2 and r["bytes"]>=16*1024**2),key=lambda k:(-ts[k]["bytes"],ts[k]["offset"],k))
    out={};pos=0
    for k in keys:
        n=ts[k]["bytes"];cut=(n//2)//ALIGN*ALIGN;tail=n-cut;extent=align(tail)
        if pos+extent>cap:continue
        out[k]=dict(cut=cut,tail=tail,offset=pos);pos+=extent
    return out,pos
class DualQ4Cuda(Q4ElasticBurstCuda):
    def upload_into(self,ptr,w):
        if isinstance(w,SplitWeight):return upload_split(self,ptr,w.parts,w.nbytes)
        return super().upload_into(ptr,w)
    def upload_pinned_async(self,ptr,a,pinned_ranges):
        if not isinstance(a,SplitWeight):return super().upload_pinned_async(ptr,a,pinned_ranges)
        if ptr not in self.alloc or not 0<a.nbytes<=self.alloc[ptr] or len(a.parts)!=2 or sum(v.nbytes for v in a.parts)!=a.nbytes:raise ValueError("split DMA geometry")
        offset=0
        for v in a.parts:
            if v.dtype!=np.uint8 or v.ndim!=1 or not v.flags.c_contiguous or not any(lo<=v.ctypes.data and v.ctypes.data+v.nbytes<=hi for lo,hi in pinned_ranges):raise ValueError("split DMA unpinned")
            self.check(self.driver.cuMemcpyHtoDAsync_v2(ptr+offset,v.ctypes.data,v.nbytes,self.copy_stream));offset+=v.nbytes;self.h2d+=v.nbytes
        self.views[ptr]=a.nbytes
class DualQ4GGUF(ExactQ4HybridGGUF):
    def __init__(self,*args,stripe_dir,stripe_cap,stripe_sha,ram_budget,**kwargs):
        self.mirror_reader=None;self.mirror_pool=None;self.mirror_pinned=[];self.stripe_enabled=False;self.stripe_calls=0
        if ram_budget<=MIRROR_RESERVE:raise MemoryError("mirror reserve")
        super().__init__(*args,ram_budget=ram_budget-MIRROR_RESERVE,**kwargs)
        try:
            root=_regular_path(stripe_dir,directory=True);p=_regular_path(root/"tails.bin");i=_regular_path(root/"index.json")
            raw=i.read_bytes()
            if len(raw)>256*1024 or hashlib.sha256(raw).hexdigest()!=stripe_sha:raise ValueError("stripe index SHA")
            idx=json.loads(raw,object_pairs_hook=_unique_object)
            if set(idx)!={"source_sha256","payload","tensors","tiers"} or idx["source_sha256"]!=self.manifest["source_sha256"]:raise ValueError("stripe index contract")
            stored=idx["tiers"]
            if set(stored)!=set(self.manifest["tensors"]) or any(v not in ("disk","ram","gpu") for v in stored.values()):raise ValueError("stripe tier schema")
            want,total=q4_selection(self.manifest,stored,stripe_cap)
            if not want or set(want)!=set(idx["tensors"]) or total!=idx["payload"] or p.stat().st_size!=total:raise ValueError("stripe active placement mismatch")
            self.stripe_index={}
            for k,rec in want.items():
                got=idx["tensors"][k]
                if set(got)!=set(rec)|{"sha256"} or any(got[x]!=rec[x] for x in rec):raise ValueError("stripe extent mismatch")
                self.stripe_index[k]=got
            self.stripe_payload=total
            self.mirror_reader=AlternatingDirectFile(p,max(r["tail"] for r in want.values())+ALIGN)
            if 2*self.mirror_reader.capacity+4*1024**2>MIRROR_RESERVE:raise MemoryError("mirror host budget")
            verify_open_stripe_pack(self.mirror_reader,self.stripe_index,total)
            self.stripe_index={k:r for k,r in self.stripe_index.items() if self.plan.tiers[k]=="disk"}
            self.active_stripe_payload=sum(align(r["tail"]) for r in self.stripe_index.values())
            if not self.stripe_index:raise ValueError("no active source stripes")
            self.mirror_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="neuraflux-q4-nvme2")
        except BaseException:self.close();raise
    def enable_pin(self,cap):
        r=self.mirror_reader
        if cap<=2*r.capacity:raise MemoryError("dual pinned cap")
        super().enable_pin(cap-2*r.capacity)
        try:
            for ptr in (r.buffer,r.second):
                self.gpu.check(self.gpu.driver.cuMemHostRegister_v2(ptr,r.capacity,0));self.mirror_pinned.append(ptr)
        except BaseException:self.close();raise
    def _load_raw(self,key,row=None,*,mapped=False):
        if not (self.stripe_enabled and self.mirror_pool and mapped and row is None and key in self.stripe_index):return super()._load_raw(key,row,mapped=mapped)
        r=self.stripe_index[key];meta=self.manifest["tensors"][key]
        f=self.mirror_pool.submit(self.mirror_reader.read_slot,r["offset"],r["tail"],True)
        a=self.direct_reader.read_slot(meta["offset"],r["cut"],True);b=f.result()
        if a.nbytes+b.nbytes!=meta["bytes"]:raise RuntimeError("stripe extent")
        self.stripe_calls+=1
        return SplitWeight((a,b),meta["bytes"])
    def _prefetch_next(self,key,using):
        if not self.enable_async:return
        nxt=self._next.get(key)
        if not nxt or nxt in self.device or self.plan.tiers[nxt]!="disk" or len(self.cfg.shapes()[nxt])!=2:return
        self.async_attempts+=1
        if not self.borrow or not self.pinned or not self.queue or self.queue[0]!=(nxt,None) or self.future is None or not self.future.done():return
        if self._prepared is not None:raise RuntimeError("async prefetch overwrite")
        a=self._load_encoded(nxt,mapped=True);self.read_bytes+=a.nbytes;self.disk_reads+=1
        dst=self.stream_ptr if using==self.stream_ptr2 else self.stream_ptr2
        bounds=[(p,p+self.direct_reader.capacity) for p in self.pinned]+[(p,p+self.mirror_reader.capacity) for p in self.mirror_pinned]
        self._borrowed_ref=a;self.gpu.upload_pinned_async(dst,a,bounds)
        self._prepared=(nxt,dst);self.stream_ops+=1;self.stream_bytes+=a.nbytes;self.async_completed+=1;self.async_bytes+=a.nbytes
    def close(self):
        super().close()
        if self.mirror_pool:self.mirror_pool.shutdown(wait=True,cancel_futures=True);self.mirror_pool=None
        for ptr in reversed(self.mirror_pinned):self.gpu.check(self.gpu.driver.cuMemHostUnregister(ptr))
        self.mirror_pinned=[]
        if self.mirror_reader:self.mirror_reader.close();self.mirror_reader=None
