"""Research-only adapter overlay on an exact compact Q4 tree.

Targets owned by native CPU group routing are refused until that path has a
separate adapter parity proof. Per-row LoRA arithmetic is identical on serial
and tree paths; no frozen base tensor is modified or copied.
"""
from .tree_verification import TreeDualQ4GGUF
from .adapter_gguf import load_adapter

class CompactAdapterMixin:
    def __init__(self,*args,adapter_dir,adapter_sha,adapter_ram_budget,expected_sha,ram_budget,**kwargs):
        self.adapter={};self.adapter_bytes=0;self.adapter_calls=0
        if type(adapter_ram_budget) is not int or not 1<=adapter_ram_budget<ram_budget:raise ValueError('adapter cap')
        super().__init__(*args,expected_sha=expected_sha,ram_budget=ram_budget-adapter_ram_budget,**kwargs)
        try:
            self.adapter,self.adapter_bytes=load_adapter(adapter_dir,adapter_sha,expected_sha,self.cfg,adapter_ram_budget)
            if any(k in getattr(self,'cpu_keys',()) or len(v)!=3 for k,v in self.adapter.items()):raise ValueError('only LoRA targets outside CPU group routing admitted')
        except BaseException:self.close();raise
    def _apply(self,key,v,base):
        if key in self.adapter:
            a,b,scale=self.adapter[key];base+=scale*(b@(a@v));self.adapter_calls+=1
        return base
    def mv(self,key,v):return self._apply(key,v,super().mv(key,v))
    def batch_mv(self,key,rows):
        base=super().batch_mv(key,rows)
        if key in self.adapter:
            for i,v in enumerate(rows):self._apply(key,v,base[i])
        return base

class CompactAdapterTree(CompactAdapterMixin,TreeDualQ4GGUF):pass
