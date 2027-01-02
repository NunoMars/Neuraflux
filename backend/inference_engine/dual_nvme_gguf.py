"""Bounded exact dual-NVMe GGUF stripe for the pinned 13B route.
One auxiliary tail file, no altered GGUF, one mirror reader and existing one-ahead schedule.
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,shutil,stat,re,time
import numpy as np
from .packed import ALIGN,align
from .alternating_disk_gguf import AlternatingQ8GGUF,AlternatingDirectFile
from .q8_batch_cuda import Q8BatchCuda
from .split_upload import upload_split

@dataclass(frozen=True)
class SplitWeight:
    parts:tuple
    nbytes:int

class DualNvmeCuda(Q8BatchCuda):
    def upload_into(self,ptr,w):
        if isinstance(w,SplitWeight):return upload_split(self,ptr,w.parts,w.nbytes)
        return super().upload_into(ptr,w)

def stripe_selection(manifest,tiers,cap):
    if type(cap) is not int or cap<0:raise ValueError('stripe cap')
    ts=manifest['tensors'];keys=sorted((k for k in ts if tiers[k]=='disk' and ts[k]['kind']=='q8_0' and k!='embed' and len(ts[k]['shape'])==2 and ts[k]['bytes']>=32*1024**2),key=lambda k:(-ts[k]['bytes'],ts[k]['offset'],k))
    out={};pos=0
    for k in keys:
        n=ts[k]['bytes'];cut=(n//2)//ALIGN*ALIGN;tail=n-cut;ext=align(tail)
        if pos+ext>cap:continue
        out[k]=dict(cut=cut,tail=tail,offset=pos);pos+=ext
    return out,pos

MAX_STRIPE_INDEX_BYTES=256*1024
_SHA256=re.compile(r"[0-9a-f]{64}\Z")

def _regular_path(path,*,directory=False):
    p=Path(path).absolute()
    for q in (p,*p.parents):
        st=q.lstat()
        if stat.S_ISLNK(st.st_mode) or getattr(st,'st_file_attributes',0)&0x400:
            raise ValueError('stripe reparse point')
        if q==p and not (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)):
            raise ValueError('stripe path type')
    return p

def _unique_object(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate index key')
        out[k]=v
    return out

def read_sealed_stripe_index(root,manifest,active_tiers,cap,expected_index_sha):
    """Authenticate the external index and verify geometry against the verified source manifest.

    Never trust an index's own hash or create a missing pack on this path.
    Stored selection must equal the original deterministic policy; all entries must
    remain disk-resident in the admitted plan. The caller verifies the open pack.
    """
    if not isinstance(expected_index_sha,str) or not _SHA256.fullmatch(expected_index_sha):
        raise ValueError('expected stripe index SHA')
    root=_regular_path(root,directory=True)
    ip=_regular_path(root/'index.json');file=_regular_path(root/'tails.bin')
    with ip.open('rb') as f:raw=f.read(MAX_STRIPE_INDEX_BYTES+1)
    if len(raw)>MAX_STRIPE_INDEX_BYTES or hashlib.sha256(raw).hexdigest()!=expected_index_sha:
        raise ValueError('sealed stripe index SHA/size')
    idx=json.loads(raw,object_pairs_hook=_unique_object)
    if not isinstance(idx,dict) or set(idx)!={'source_sha256','payload','tensors','tiers'}:
        raise ValueError('stripe index schema')
    if idx['source_sha256']!=manifest['source_sha256']:
        raise ValueError('stripe source SHA')
    stored=idx['tiers'];tensors=idx['tensors'];keys=set(manifest['tensors'])
    for tiers in (stored,active_tiers):
        if not isinstance(tiers,dict) or set(tiers)!=keys or any(v not in ('disk','ram','gpu') for v in tiers.values()):
            raise ValueError('stripe tier schema')
    expected,payload=stripe_selection(manifest,stored,cap)
    if (not expected or type(idx['payload']) is not int or idx['payload']!=payload
            or not isinstance(tensors,dict) or set(tensors)!=set(expected)
            or file.stat().st_size!=payload):
        raise ValueError('stripe payload geometry')
    ordered={}
    for k,e in expected.items():
        r=tensors[k]
        if active_tiers[k]!='disk':raise ValueError('stripe active tier mismatch')
        if (not isinstance(r,dict) or set(r)!=set(e)|{'sha256'}
                or any(type(r[key]) is not int or r[key]!=value for key,value in e.items())
                or not isinstance(r['sha256'],str) or not _SHA256.fullmatch(r['sha256'])):
            raise ValueError('stripe extent geometry')
        ordered[k]=r
    return file,ordered,payload

def select_sealed_subset(manifest,active_tiers,cap,full_index):
    """Use only already authenticated tails still selected by the new disk plan.

    Offsets stay those in the sealed full pack; no rewriting or copying tails.
    Caller must authenticate and verify the full pack before selection.
    """
    expected,payload=stripe_selection(manifest,active_tiers,cap)
    if not expected:raise ValueError('empty active stripe selection')
    subset={}
    for key,want in expected.items():
        got=full_index.get(key)
        if got is None or got['cut']!=want['cut'] or got['tail']!=want['tail'] or active_tiers[key]!='disk':
            raise ValueError('active stripe missing or changed extent')
        subset[key]=got
    return subset,payload


def verify_open_stripe_pack(reader,index,payload):
    """Verify every byte from the same read-only Windows handle used for inference.

    The underlying DirectFile denies sharing for writes/deletion while open.
    Padding is verified too; the verifier uses borrowed views, no pack copies.
    """
    if reader.file_size!=payload:raise ValueError('stripe open size')
    for r in index.values():
        extent=align(r['tail']); raw=reader.read_slot(r['offset'],extent,True)
        if raw.nbytes!=extent or hashlib.sha256(raw[:r['tail']]).hexdigest()!=r['sha256']:
            raise ValueError('sealed stripe tail SHA')
        if np.any(raw[r['tail']:]):raise ValueError('stripe padding')


def wait_weight(future,deadline):
    """Bound the request wait. A timeout faults the engine; never reuse live buffers."""
    try:
        return future.result(timeout=None if deadline is None else max(0,deadline-time.monotonic()))
    except FutureTimeout as exc:
        future.cancel()
        raise RuntimeError("dual-drive weight read exceeded request deadline; restart required") from exc

class DualNvmeGGUF(AlternatingQ8GGUF):
    def __init__(self,*args,stripe_dir,stripe_cap,expected_stripe_index_sha=None,stripe_source_tiers=None,**kwargs):
        if stripe_source_tiers is not None and expected_stripe_index_sha is None:raise ValueError("subset requires authenticated existing pack")
        self.request_deadline=None;self.stripe_enabled=False;self.stripe_index={};self.mirror_reader=None;self.mirror_pool=None;self.stripe_calls=0
        super().__init__(*args,**kwargs)
        try:
            self.stripe_reopened=expected_stripe_index_sha is not None
            self.stripe_verify_s=0.0
            if self.stripe_reopened:
                start=time.perf_counter()
                source_tiers=self.plan.tiers if stripe_source_tiers is None else stripe_source_tiers
                file,full_index,self.stripe_payload=read_sealed_stripe_index(stripe_dir,self.manifest,source_tiers,stripe_cap,expected_stripe_index_sha)
                self.stripe_index=full_index
                self.mirror_reader=AlternatingDirectFile(file,max(r['tail'] for r in full_index.values())+ALIGN)
                if 2*self.mirror_reader.capacity>self.mirror_reserve:raise MemoryError('mirror buffers exceeded explicit reserve')
                verify_open_stripe_pack(self.mirror_reader,full_index,self.stripe_payload)
                self.stripe_active_payload=self.stripe_payload
                if stripe_source_tiers is not None:
                    self.stripe_index,self.stripe_active_payload=select_sealed_subset(self.manifest,self.plan.tiers,stripe_cap,full_index)
                self.stripe_verify_s=time.perf_counter()-start
                self.stripe_manifest_sha=expected_stripe_index_sha
                self.mirror_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='neuraflux-nvme2')
                return
            raise ValueError("An authenticated existing stripe pack is required")
        except BaseException:self.close();raise

    def _plan(self,ram_budget,gpu_budget,extra_work):
        largest=max(r['bytes'] for k,r in self.manifest['tensors'].items() if r['kind']=='q8_0' and k!='embed' and len(r['shape'])==2)
        tail=largest-(largest//2)//ALIGN*ALIGN
        self.mirror_reserve=2*align(tail+ALIGN)+4*1024**2
        return super()._plan(ram_budget,gpu_budget,extra_work+self.mirror_reserve)

    def _load_encoded(self,key,*,mapped=False,row=None):
        if mapped and self.executor is not None:
            if not self.queue or self.queue[0]!=(key,row):raise RuntimeError("prefetch sequence divergence")
            ts=time.perf_counter();a=wait_weight(self.future,self.request_deadline);self.prefetch_wait_s+=time.perf_counter()-ts
            self.queue.pop(0);self.future=None;self._schedule();return a
        return self._load_raw(key,row,mapped=mapped)

    def _load_raw(self,key,row=None,*,mapped=False):
        if not (self.stripe_enabled and self.mirror_pool and mapped and row is None and key in self.stripe_index):
            return super()._load_raw(key,row,mapped=mapped)
        deadline=self.request_deadline
        r=self.stripe_index[key];meta=self.manifest['tensors'][key]
        f=self.mirror_pool.submit(self.mirror_reader.read_slot,r['offset'],r['tail'],True)
        a=self.direct_reader.read_slot(meta['offset'],r['cut'],True);b=wait_weight(f,deadline)
        if a.nbytes+b.nbytes!=meta['bytes']:raise RuntimeError('stripe extent mismatch')
        self.stripe_calls+=1
        return SplitWeight((a,b),meta['bytes'])

    def close(self):
        # Do not free shared buffers until outstanding reads actually complete.
        # The request is already faulted and responds with restart-required.
        super().close()
        if self.mirror_pool:self.mirror_pool.shutdown(wait=True,cancel_futures=True);self.mirror_pool=None
        if self.mirror_reader:self.mirror_reader.close();self.mirror_reader=None
