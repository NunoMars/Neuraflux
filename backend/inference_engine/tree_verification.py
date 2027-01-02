"""Shared-prefix tree verification. Exact greedy path, bounded layer-local scratch.
The anchor is verified already; every other node is untrusted until the target
selects it. Siblings never read one another's KV. No weight modifications.
"""
import numpy as np
from .gguf import parse
from .gguf_direct import describe_header,GGUFEngine
from .dual_q4_nvme import DualQ4GGUF

class TreeVerifierMixin:
    def __init__(self,path,*,context,ram_budget,single_prefill_rows=16,**kwargs):
        self.tree_nodes=None;self.tree_scratch=None;self.tree_poisoned=False
        cfg,_=describe_header(parse(path),context)
        if single_prefill_rows not in (4,8,16):raise ValueError("tree width")
        self.tree_reserve_bytes=cfg.kv_bytes//context*single_prefill_rows+cfg.kv_bytes//cfg.layers+4*1024**2
        if ram_budget<=self.tree_reserve_bytes:raise MemoryError("tree KV reserve")
        super().__init__(path,context=context,ram_budget=ram_budget-self.tree_reserve_bytes,single_prefill_rows=single_prefill_rows,**kwargs)
        try:
            self.tree_nodes=np.empty((2,cfg.layers,single_prefill_rows,cfg.kv_heads,cfg.head_dim),dtype=np.float32)
            self.tree_scratch=np.empty((2,context,cfg.kv_heads,cfg.head_dim),dtype=np.float32)
            if self.tree_nodes.nbytes+self.tree_scratch.nbytes>self.tree_reserve_bytes:raise MemoryError("tree actual allocation")
        except BaseException:self.close();raise
    def close(self):
        self.tree_nodes=None;self.tree_scratch=None
        super().close()
    def verify_tree(self,anchor,children):
        """children: ordered (parent row, token) pairs; row zero is anchor."""
        if self.closed or self.tree_poisoned or self.tree_nodes is None:raise RuntimeError("tree unavailable")
        children=list(children)
        if not 1<=len(children)<self.single_prefill_rows:raise ValueError("tree width")
        if type(anchor) is not int or not 0<=anchor<self.cfg.vocab:raise ValueError("tree anchor")
        tokens=[anchor];ancestors=[(0,)];edges={}
        for i,pair in enumerate(children,1):
            if not isinstance(pair,(tuple,list)) or len(pair)!=2:raise ValueError("tree edge")
            parent,token=pair
            if type(parent) is not int or not 0<=parent<i or type(token) is not int or not 0<=token<self.cfg.vocab or (parent,token) in edges:raise ValueError("tree invalid edge")
            tokens.append(token);ancestors.append(ancestors[parent]+(i,));edges[parent,token]=i
        base=self.pos;positions=[base+len(a)-1 for a in ancestors]
        if max(positions)>=self.cfg.context:raise ValueError("tree context")
        def compute():
            self._batch_queue(tokens)
            logits=self._batch_logits(tokens,positions,None,tree=(ancestors,self.tree_nodes,self.tree_scratch,base))
            self._check_batch_queue()
            return logits
        try:
            logits=self._bounded_decode(compute) if hasattr(self,"_bounded_decode") else compute()
            row=0;accepted=[];trace=[];winner=[0]
            while (row,int(logits[row].argmax())) in edges:
                token=int(logits[row].argmax());trace.append(logits[row].copy());accepted.append(token)
                row=edges[row,token];winner.append(row)
            for j,index in enumerate(winner):
                self.kv[:,:,base+j]=self.tree_nodes[:,:,index]
            self.pos=base+len(winner)
            return accepted,np.array(trace),logits[row].copy()
        except BaseException:self.tree_poisoned=True;raise

class TreeGGUF(TreeVerifierMixin,GGUFEngine):pass
class TreeDualQ4GGUF(TreeVerifierMixin,DualQ4GGUF):pass
