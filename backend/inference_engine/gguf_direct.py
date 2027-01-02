"""Direct GGUF serving: immutable original file, no full converted copy.
Optional uncached file reads and one reusable GPU staging buffer for nonresident matrices.
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .gguf import parse,config_from_header,mapping,TYPES
from .quant import QuantEngine,encoded_shape
from .runtime import sha256
from .packed import DirectFile,ALIGN


def describe(path,expected_sha,context):
    path=Path(path)
    if sha256(path)!=expected_sha:raise ValueError("GGUF artifact SHA")
    return describe_header(parse(path),context,expected_sha)


def describe_header(h,context,expected_sha=None):
    """Plan from parsed tensor metadata only; does not attest file identity."""
    cfg=config_from_header(h,context)
    names=mapping(cfg)
    if names["head"] not in h["tensors"]:names["head"]=names["embed"]
    if set(names.values())!=set(h["tensors"]):raise ValueError("unexpected GGUF tensor set")
    regions=[];spec={}
    for key,source in names.items():
        t=h["tensors"][source];shape=cfg.shapes()[key];kind=TYPES.get(t["type_id"])
        if t["shape"]!=shape or kind is None:raise ValueError(f"unsupported tensor {source}")
        if key.endswith("norm") and kind!="f32":raise ValueError("direct norm must be FP32")
        eshape=encoded_shape(shape,kind)
        dtype=np.dtype({"f32":"<f4","f16":"<f2"}.get(kind,"u1"))
        n=math.prod(eshape)*dtype.itemsize
        off=h["data_offset"]+t["offset"]
        if off%h["alignment"] or off+n>h["size"]:raise ValueError("invalid GGUF extent")
        regions.append((off,off+n,source))
        spec[key]={"offset":off,"bytes":n,"shape":list(shape),"encoded_shape":eshape,"kind":kind,"dtype":dtype.str,"source":source}
    regions=sorted(set(regions))
    if any(a[1]>b[0] for a,b in zip(regions,regions[1:])):raise ValueError("overlapping GGUF tensors")
    return cfg,{"schema":1,"architecture":"direct_dense_llama_gguf","config":vars(cfg),"source_sha256":expected_sha,"tensors":spec}


class GGUFEngine(QuantEngine):
    def __init__(self,path,*,expected_sha,context,ram_budget,gpu_budget=0,gpu=None,stream_gpu=False,direct=False,prefetch=False,reserve_prefetch=False,single_prefill_rows=4,elastic=False,elastic_slots=1):
        self._preopened=self._describe(path,expected_sha,context)
        self.direct_reader=None
        self.executor=None;self.future=None;self.queue=[];self.prefetch_wait_s=0.0
        if prefetch and not direct:raise ValueError("prefetch requires direct file tier")
        self._elastic_plan=None
        if elastic_slots not in (1,2) or (elastic_slots!=1 and not elastic):raise ValueError("elastic slot count")
        if elastic:
            if not (direct and prefetch and stream_gpu and gpu is not None):raise ValueError("elastic requires pinned direct GPU streaming")
            from .elastic_stream_plan import choose_elastic_plan
            self._elastic_plan=choose_elastic_plan(*self._preopened,ram_budget,gpu_budget,rows=single_prefill_rows,slots=elastic_slots)
        extra=0
        try:
            if direct:
                max_encoded=max(r["bytes"] for r in self._preopened[1]["tensors"].values())
                if self._elastic_plan is not None:max_encoded=self._elastic_plan.direct_bytes
                extra=max_encoded+2*ALIGN
                if reserve_prefetch or prefetch:extra+=max_encoded
                self.direct_reader=DirectFile(path,max_encoded+ALIGN,allow_tail=True)
            super().__init__(path,ram_budget=ram_budget,gpu_budget=gpu_budget,gpu=gpu,stream_gpu=stream_gpu,extra_work=extra,single_prefill_rows=single_prefill_rows)
            self.disk_sequence=[k for k in self.cfg.shapes() if self.plan.tiers[k]=="disk"]
            if prefetch:self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="neuraflux-nvme")
        except BaseException:
            if self.direct_reader:self.direct_reader.close();self.direct_reader=None
            raise

    def _describe(self,path,expected_sha,context):return describe(path,expected_sha,context)

    def _open(self,root):return self._preopened

    def _schedule(self):
        if self.executor and self.queue:
            self.future=self.executor.submit(self._load_raw,*self.queue[0],mapped=True)

    def step(self,token):
        if self.executor:
            if self.queue or self.future is not None:raise RuntimeError("previous prefetch incomplete")
            self.queue=[(k,token if k=="embed" else None) for k in self.disk_sequence]
            self._schedule()
        out=super().step(token)
        if self.executor and (self.queue or self.future is not None):raise RuntimeError("prefetch sequence incomplete")
        return out


    def _batch_queue(self,tokens,*,skip_head=False):
        if self.executor:
            if self.queue or self.future is not None:raise RuntimeError("previous prefetch incomplete")
            self.queue=[]
            for key in self.disk_sequence:
                if skip_head and key in ("norm","head"):continue
                if key=="embed":self.queue.extend((key,t) for t in tokens)
                else:self.queue.append((key,None))
            self._schedule()
    def _check_batch_queue(self):
        if self.executor and (self.queue or self.future is not None):raise RuntimeError("batch prefetch incomplete")

    def batch_step(self,tokens):
        self._batch_queue(tokens)
        out=super().batch_step(tokens)
        self._check_batch_queue()
        return out

    def prefill_step(self,tokens,*,last):
        self._batch_queue(tokens,skip_head=not last)
        out=super().prefill_step(tokens,last=last)
        self._check_batch_queue()
        return out


    def _read(self,key):
        a=self._load_encoded(key,mapped=self.plan.tiers[key]=="disk")
        self.read_bytes+=a.nbytes;self.disk_reads+=1
        return a

    def _load_encoded(self,key,*,mapped=False,row=None):
        if mapped and self.executor is not None:
            if not self.queue or self.queue[0]!=(key,row):raise RuntimeError("prefetch sequence divergence")
            ts=time.perf_counter();a=self.future.result();self.prefetch_wait_s+=time.perf_counter()-ts
            self.queue.pop(0);self.future=None;self._schedule()
            return a
        return self._load_raw(key,row,mapped=mapped)

    def _load_raw(self,key,row=None,*,mapped=False):
        r=self.manifest["tensors"][key]
        offset=r["offset"];shape=r["encoded_shape"];n=r["bytes"];dtype=np.dtype(r["dtype"])
        if row is not None:
            if not 0<=row<shape[0]:raise ValueError("row bounds")
            n=math.prod(shape[1:])*dtype.itemsize
            offset+=row*n;shape=(1,*shape[1:])
        if mapped and self.direct_reader is not None:
            return np.frombuffer(self.direct_reader.read(offset,n),dtype=dtype).reshape(shape)
        a=np.memmap(self.root,dtype=dtype,mode="r",offset=offset,shape=shape)
        return a if mapped else np.array(a,copy=True)

    def rope(self,v,pos):
        # Original Llama/Mistral GGUF Q/K row orientation is interleaved.
        # Avoid any row reordering or duplicate file, rotate pairs in place order.
        h=v.shape[-1]//2
        freq=self.cfg.rope_theta**(-np.arange(h,dtype=np.float32)/h)
        angle=np.float32(pos)*freq
        a,b=v[...,::2],v[...,1::2]
        out=np.empty_like(v)
        out[...,::2]=a*np.cos(angle)-b*np.sin(angle)
        out[...,1::2]=a*np.sin(angle)+b*np.cos(angle)
        return out

    def close(self):
        if self.executor:self.executor.shutdown(wait=True,cancel_futures=True);self.executor=None
        super().close()
        if self.direct_reader:self.direct_reader.close();self.direct_reader=None



