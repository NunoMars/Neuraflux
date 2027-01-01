"""Research hybrid GGUF with explicit additional Q8 batch device scratch."""
import numpy as np
from .gguf_direct import GGUFEngine
class Q8BatchGGUF(GGUFEngine):
    def __init__(self,path,*,expected_sha,context,gpu,gpu_budget,**kwargs):
        self.batch_scratch_bytes=0;self.batch_enabled=True;self.batch_calls=0
        before=gpu.used
        # The parent verifies the GGUF exactly once; _plan sees its verified cfg.
        super().__init__(path,expected_sha=expected_sha,context=context,gpu=gpu,gpu_budget=gpu_budget,**kwargs)
        try:
            n=max(self.cfg.ffn,self.cfg.width);m=max(self.cfg.ffn,self.cfg.width,self.cfg.vocab)
            gpu.prepare_batch(n,m)
            if gpu.used-before>gpu_budget:raise MemoryError("engine GPU cap")
        except BaseException:self.close();raise
    def _plan(self,ram_budget,gpu_budget,extra_work):
        n=max(self.cfg.ffn,self.cfg.width);m=max(self.cfg.ffn,self.cfg.width,self.cfg.vocab)
        self.batch_scratch_bytes=16*(n+m)
        if gpu_budget<=self.batch_scratch_bytes:raise MemoryError("batch scratch cap")
        return super()._plan(ram_budget,gpu_budget-self.batch_scratch_bytes,extra_work)
    def batch_mv(self,key,rows):
        typ=self.manifest["tensors"][key]["kind"];shape=self.cfg.shapes()[key]
        if not self.batch_enabled or typ!="q8_0" or len(rows)<2 or (key not in self.device and self.stream_ptr is None):
            return super().batch_mv(key,rows)
        ptr=self.device.get(key)
        if ptr is None:
            if key in self.ram:a=self.ram[key]
            else:
                a=self._load_encoded(key,mapped=True);self.read_bytes+=a.nbytes;self.disk_reads+=1
            self.gpu.upload_into(self.stream_ptr,a);self.stream_ops+=1;self.stream_bytes+=a.nbytes;ptr=self.stream_ptr
        if len(rows)>8:raise ValueError("wide Q8 batch limit")
        self.gpu_ops+=len(rows)
        if len(rows)<=4:
            self.batch_calls+=1
            return self.gpu.quant_batch(ptr,shape,rows)
        # One encoded matrix transfer for both four-position kernels; the
        # same row reduction and the existing four-row scratch are preserved.
        chunks=[self.gpu.quant_batch(ptr,shape,rows[i:i+4]) for i in range(0,len(rows),4)]
        self.batch_calls+=len(chunks)
        return np.concatenate(chunks,axis=0)
