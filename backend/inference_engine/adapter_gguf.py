"""Separate LoRA adapters for direct GGUF hybrid serving, no base merge.
The manifest explicitly binds the base SHA and GGUF row orientation.
Only FP32 adapter payloads with immutable hashes are accepted.
"""
import hashlib,io,json
from pathlib import Path
import math
import numpy as np
from .gguf_direct import GGUFEngine,describe
from .runtime import sha256

def export_adapter(dest,base_sha,cfg,adapters):
    """Schema 1: LoRA triples; schema 2: magnitude quadruples with sealed row gains."""
    dest=Path(dest)
    if len(base_sha)!=64 or any(c not in "0123456789abcdef" for c in base_sha):raise ValueError("base sha")
    specs={}
    for key,entry in adapters.items():
        if len(entry) not in (3,4):raise ValueError("adapter entry")
        a,b,alpha=entry[:3]
        gain=entry[3] if len(entry)==4 else None
        shape=cfg.shapes().get(key)
        if shape is None or len(shape)!=2 or key in ("embed","head"):raise ValueError("adapter target")
        a=np.asarray(a,dtype=np.float32);b=np.asarray(b,dtype=np.float32)
        if a.ndim!=2 or b.ndim!=2 or not a.shape[0] or a.shape[0]>min(shape) or a.shape[1]!=shape[1] or b.shape!=(shape[0],a.shape[0]) or not np.isfinite(a).all() or not np.isfinite(b).all() or not math.isfinite(alpha):raise ValueError("adapter geometry")
        if gain is not None:
            gain=np.asarray(gain,dtype=np.float32)
            if gain.shape!=(shape[0],) or not np.isfinite(gain).all():raise ValueError("adapter row gains")
        specs[key]=(a,b,float(alpha),gain)
    if not specs:raise ValueError("empty adapter")
    dest.mkdir(parents=True,exist_ok=False)
    schema=2 if any(v[3] is not None for v in specs.values()) else 1
    m={"schema":schema,"base_sha256":base_sha,"layout":"direct_gguf_rows","targets":{}}
    for key,(a,b,alpha,gain) in specs.items():
        row={"rank":a.shape[0],"alpha":alpha}
        if schema==2:row["method"]="magnitude" if gain is not None else "lora"
        tensors=(("A",a),("B",b)) if gain is None else (("A",a),("B",b),("G",gain))
        for name,val in tensors:
            p=dest/(key+"."+name+".npy");np.save(p,val,allow_pickle=False)
            row[name]={"sha256":sha256(p),"bytes":val.nbytes}
        m["targets"][key]=row
    (dest/"manifest.json").write_text(json.dumps(m,sort_keys=True),encoding="utf-8")
    return sha256(dest/"manifest.json")


def _verified_manifest(path,expected_sha):
    if path.is_symlink():raise ValueError("adapter manifest integrity")
    with path.open("rb") as f:raw=f.read(1024*1024+1)
    if len(raw)>1024*1024 or hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError("adapter manifest integrity")
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ValueError("duplicate adapter manifest key")
            out[k]=v
        return out
    return json.loads(raw,object_pairs_hook=unique)


def _verified_tensor(path,shape,spec):
    """Hash the actual header and immutable in-memory array; never reopen.

    Shape and byte length are checked before allocating the FP32 payload.
    Reading directly into the final array avoids a second full tensor copy.
    """
    expected=4*math.prod(shape)
    if path.is_symlink() or not isinstance(spec,dict) or spec.get("bytes")!=expected:raise ValueError("adapter tensor integrity")
    with path.open("rb") as f:
        magic=f.read(8);version=np.lib.format.read_magic(io.BytesIO(magic))
        if version not in ((1,0),(2,0),(3,0)):raise ValueError("adapter npy version")
        n=2 if version==(1,0) else 4;size=f.read(n)
        if len(size)!=n:raise ValueError("adapter header length")
        h=int.from_bytes(size,"little")
        if not 1<=h<=4096:raise ValueError("adapter header size")
        hdr=f.read(h)
        if len(hdr)!=h or (version==(3,0) and not hdr.isascii()):raise ValueError("adapter header encoding")
        parser=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        actual_shape,fortran,dtype=parser(io.BytesIO(size+hdr),max_header_size=4096)
        if actual_shape!=shape or dtype!=np.dtype(np.float32):raise ValueError("adapter values")
        flat=np.empty(math.prod(shape),dtype=np.float32);view=memoryview(flat).cast("B");pos=0
        while pos<expected:
            got=f.readinto(view[pos:])
            if not got:raise ValueError("short adapter tensor")
            pos+=got
        if f.read(1):raise ValueError("trailing adapter tensor bytes")
        dig=hashlib.sha256(magic+size+hdr);dig.update(view)
        if dig.hexdigest()!=spec.get("sha256") or not np.isfinite(flat).all():raise ValueError("adapter tensor integrity or values")
    view.release();flat.setflags(write=False)
    return flat.reshape(shape,order="F" if fortran else "C")


def load_adapter(root,expected_manifest_sha,base_sha,cfg,budget):
    root=Path(root);p=root/"manifest.json"
    m=_verified_manifest(p,expected_manifest_sha)
    if not isinstance(m,dict):raise ValueError("adapter contract")
    schema=m.get("schema")
    if type(schema) is not int or schema not in (1,2) or m.get("base_sha256")!=base_sha or m.get("layout")!="direct_gguf_rows" or not isinstance(m.get("targets"),dict) or not m["targets"]:raise ValueError("adapter contract")
    payload=0;checked={}
    for key,row in m["targets"].items():
        if not isinstance(row,dict):raise ValueError("adapter target fields")
        s=cfg.shapes().get(key);rank=row.get("rank")
        if s is None or len(s)!=2 or key in ("embed","head") or type(rank) is not int or not 1<=rank<=min(s) or not math.isfinite(row["alpha"]):raise ValueError("adapter dimensions")
        method="lora" if schema==1 else row.get("method")
        if method not in ("lora","magnitude"):raise ValueError("adapter method")
        names={"rank","alpha","A","B"} | ({"method"} if schema==2 else set()) | ({"G"} if method=="magnitude" else set())
        if set(row)!=names:raise ValueError("adapter target fields")
        checked[key]=(row,s,rank,method)
        payload+=4*rank*(s[0]+s[1])+(4*s[0] if method=="magnitude" else 0)
    if type(budget) is not int or budget<0 or payload>budget:raise MemoryError("adapter RAM budget")
    out={}
    for key,(row,s,rank,method) in checked.items():
        vals=[]
        tensors=(("A",(rank,s[1])),("B",(s[0],rank)))
        if method=="magnitude":tensors+=(("G",(s[0],)),)
        for name,shape in tensors:
            p=root/(key+"."+name+".npy")
            vals.append(_verified_tensor(p,shape,row[name]))
        out[key]=(vals[0],vals[1],np.float32(row["alpha"]/rank),vals[2]) if method=="magnitude" else (vals[0],vals[1],np.float32(row["alpha"]/rank))
    return out,payload

class AdapterGGUFEngine(GGUFEngine):
    """CPU-side low-rank overlay; same immutable base placement and KV logic.
    This is not yet a resident-graph adapter backend.
    """
    def __init__(self,path,*,adapter_dir,adapter_sha,adapter_ram_budget,expected_sha,context,ram_budget,**kwargs):
        cfg,_=describe(path,expected_sha,context)
        if adapter_ram_budget>=ram_budget:raise MemoryError("adapter cap leaves no base budget")
        self.adapter,self.adapter_bytes=load_adapter(adapter_dir,adapter_sha,expected_sha,cfg,adapter_ram_budget)
        super().__init__(path,expected_sha=expected_sha,context=context,ram_budget=ram_budget-adapter_ram_budget,**kwargs)
    def mv(self,key,v):
        base=super().mv(key,v)
        if key in self.adapter:
            entry=self.adapter[key];a,b,scale=entry[:3]
            base+=scale*(b@(a@v))
            if len(entry)==4:base*=entry[3]
        return base
    def batch_mv(self,key,rows):
        base=super().batch_mv(key,rows)
        if key in self.adapter:
            entry=self.adapter[key];a,b,scale=entry[:3]
            base+=scale*((rows@a.T)@b.T)
            if len(entry)==4:base*=entry[3]
        return base
