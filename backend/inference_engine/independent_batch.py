"""Independent batched decode. Reuses all existing quant kernels.
No external service, no cross-request prefix/KV sharing. Fixed admission, no dynamic eviction.
"""
import numpy as np
from .quant import QuantEngine
from .gguf_direct import GGUFEngine
from .alternating_disk_gguf import AlternatingQ8GGUF


class IndependentBatchMixin:
    def __init__(self,*args,streams=2,prefill_rows=4,**kwargs):
        if type(streams) is not int or not 2<=streams<=4:
            raise ValueError('independent streams must be 2..4')
        if type(prefill_rows) is not int or prefill_rows not in (4,8):raise ValueError("prefill rows must be 4 or 8")
        self.prefill_rows=prefill_rows
        self.stream_count=streams
        self.stream_caches=[];self.stream_positions=None;self.stream_poisoned=False
        super().__init__(*args,**kwargs)
        try:
            self.stream_caches=[self.kv]+[np.zeros_like(self.kv) for _ in range(streams-1)]
        except BaseException:
            self.close();raise

    def _plan(self,ram_budget,gpu_budget,extra_work):
        # Reserve extra complete KV arrays plus conservative per-row activation scratch.
        c=self.cfg
        # The 8-row experimental path reserves extra host intermediates and
        # float32 output copies before model placement; GPU per-row scratch
        # remains governed by the unchanged GPU budget and serial matvec.
        extra_rows=self.prefill_rows-4
        activation_upper=extra_rows*4*(32*max(c.ffn,c.width,c.vocab)+4*c.heads*c.context)
        self.independent_extra_bytes=(self.stream_count-1)*c.kv_bytes+4*1024**2+activation_upper
        return super()._plan(ram_budget,gpu_budget,extra_work+self.independent_extra_bytes)

    def close(self):
        self.stream_caches.clear();self.stream_positions=None
        super().close()

    def independent_begin(self):
        if self.closed or self.stream_poisoned:raise RuntimeError('invalid independent session')
        if self.stream_positions is not None:raise RuntimeError('session already active')
        self.stream_positions=[0]*self.stream_count
        self.pos=0

    def independent_end(self):
        if self.stream_positions is None or self.stream_poisoned:raise RuntimeError('no usable session')
        self.stream_positions=None;self.pos=0

    def reset(self):
        if self.stream_positions is not None:raise RuntimeError('independent session active')
        return super().reset()

    def step(self,token):
        if self.stream_positions is not None:raise RuntimeError('independent session active')
        return super().step(token)

    def batch_step(self,tokens):
        if self.stream_positions is not None:raise RuntimeError('independent session active')
        return super().batch_step(tokens)

    def rewind(self,position):
        if self.stream_positions is not None:raise RuntimeError('independent session active')
        return super().rewind(position)

    def independent_step(self,slots,tokens):
        """One next token per distinct request; no repeated slot in decode."""
        return self._independent_rows(slots,tokens,allow_repeat=False)

    def independent_prefill(self,slots,tokens):
        """Up to the admitted prefill row limit across one or more requests.
        Within each slot, input order is chronological. All KV remain isolated.
        """
        return self._independent_rows(slots,tokens,allow_repeat=True)

    def _independent_rows(self,slots,tokens,*,allow_repeat):
        if self.closed or self.stream_poisoned or self.stream_positions is None:
            raise RuntimeError('independent session not available')
        max_rows=self.prefill_rows if allow_repeat else self.stream_count
        if not 1<=len(slots)==len(tokens)<=max_rows:
            raise ValueError('invalid rows')
        if any(type(s) is not int or not 0<=s<self.stream_count for s in slots):raise ValueError('invalid slot')
        if not allow_repeat and len(set(slots))!=len(slots):raise ValueError('duplicate decode slot')
        if any(type(t) is not int or not 0<=t<self.cfg.vocab for t in tokens):raise ValueError('invalid token')
        next_positions=self.stream_positions.copy();positions=[]
        for s in slots:
            positions.append(next_positions[s]);next_positions[s]+=1
        if any(p>=self.cfg.context for p in positions):raise ValueError('context exceeded')
        try:
            if getattr(self,'executor',None):
                if self.queue or self.future is not None:raise RuntimeError('previous prefetch incomplete')
                for key in self.disk_sequence:
                    if key=='embed':self.queue.extend((key,t) for t in tokens)
                    else:self.queue.append((key,None))
                self._schedule()
            out=self._batch_logits(tokens,positions,[self.stream_caches[s] for s in slots])
            if getattr(self,'executor',None) and (self.queue or self.future is not None):raise RuntimeError('prefetch incomplete')
        except BaseException:
            self.stream_poisoned=True;raise
        self.stream_positions=next_positions
        return out


class IndependentQuantEngine(IndependentBatchMixin,QuantEngine):
    pass


class IndependentQ8GGUF(IndependentBatchMixin,AlternatingQ8GGUF):
    def __init__(self,*args,prefill_rows=4,**kwargs):
        if prefill_rows!=4:raise ValueError('fused Q8 prefill is qualified for four rows only')
        super().__init__(*args,prefill_rows=prefill_rows,**kwargs)


class IndependentGGUF(IndependentBatchMixin,GGUFEngine):
    pass
