"""Exact single-position RAM routing: native AVX2, GPU bursts, existing async SSD DMA."""
from concurrent.futures import ThreadPoolExecutor
from .q4_elastic_burst import Q4ElasticBurstGGUF
from .q4_exact_cpu import ExactQ4CPU
class ExactQ4HybridGGUF(Q4ElasticBurstGGUF):
    cpu_shapes=frozenset(((7168,7168),(20480,7168),(7168,20480)))
    cpu_reserve_bytes=64*1024**2
    def __init__(self,*args,native_dll,native_sha,ram_budget,**kwargs):
        self.cpu=None;self.group_pool=None;self.cpu_enabled=False;self.parallel_groups=0;self.cpu_calls=0;self.cpu_saved_h2d=0;self.cpu_dma_overlap=0
        if ram_budget<=self.cpu_reserve_bytes:raise MemoryError("exact CPU reserve")
        super().__init__(*args,ram_budget=ram_budget-self.cpu_reserve_bytes,**kwargs)
        try:
            self.cpu=ExactQ4CPU(native_dll,native_sha,threads=6)
            self.group_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="neuraflux-cpu-group")
            self.wide_enabled=False
            self.cpu_keys=frozenset(k for k in self.ram if k!="embed" and self.manifest["tensors"][k]["kind"]=="q4_0" and tuple(self.cfg.shapes()[k]) in self.cpu_shapes)
            if not self.cpu_keys:raise ValueError("no qualified CPU RAM tensors")
        except BaseException:self.close();raise
    def _cpu_mv(self,key,v):
        if self._prepared is not None or self._borrowed_ref is not None:raise RuntimeError("CPU route unexpected staged matrix")
        a=self.ram[key];prior=self.async_completed
        # The same two pinned SSD slots and existing next-disk matrix contract.
        if self._decode_active:self._prefetch_next(key,self.stream_ptr2)
        try:
            result=self.cpu.mv(a,self.cfg.shapes()[key],v)
        finally:
            if self._prepared is not None:
                self.gpu.check(self.gpu.driver.cuStreamSynchronize(self.gpu.copy_stream));self._borrowed_ref=None
        self.cpu_calls+=1;self.cpu_saved_h2d+=a.nbytes;self.cpu_dma_overlap+=self.async_completed-prior
        return result
    def mv(self,key,v):
        if self.cpu_enabled and key in self.cpu_keys:return self._cpu_mv(key,v)
        return super().mv(key,v)
    def batch_mv(self,key,rows):
        if self.cpu_enabled and key in self.cpu_keys and len(rows)==1:return self._cpu_mv(key,rows[0])[None,:]
        return super().batch_mv(key,rows)
    def _group(self,keys,x,*,batch):
        eligible=[k for k in keys if k in self.cpu_keys]
        if not self.cpu_enabled or not eligible or len(eligible)==len(keys):
            return super().batch_project(keys,x) if batch else super().project(keys,x)
        v=x[0] if batch else x
        def compute():
            return {k:self.cpu.mv(self.ram[k],self.cfg.shapes()[k],v) for k in eligible}
        f=self.group_pool.submit(compute);results={}
        try:
            for k in keys:
                if k not in eligible:results[k]=self.batch_mv(k,x) if batch else self.mv(k,x)
        finally:
            got=f.result()
        for k,z in got.items():
            results[k]=z[None,:] if batch else z
            self.cpu_calls+=1;self.cpu_saved_h2d+=self.ram[k].nbytes
        self.parallel_groups+=1
        return tuple(results[k] for k in keys)
    def project(self,keys,x):
        return self._group(keys,x,batch=False)
    def batch_project(self,keys,x):
        if len(x)==1:return self._group(keys,x,batch=True)
        return super().batch_project(keys,x)
    def close(self):
        if self.group_pool is not None:self.group_pool.shutdown(wait=True,cancel_futures=True);self.group_pool=None
        if self.cpu is not None:self.cpu.close();self.cpu=None
        super().close()
