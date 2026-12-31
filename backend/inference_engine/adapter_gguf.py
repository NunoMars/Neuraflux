"""Separate LoRA adapters for direct GGUF hybrid serving, no base merge.
The manifest explicitly binds the base SHA and GGUF row orientation.
Only FP32 adapter payloads with immutable hashes are accepted.
"""
import json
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

def load_adapter(root,expected_manifest_sha,base_sha,cfg,budget):
    root=Path(root);p=root/"manifest.json"
    if p.is_symlink() or p.stat().st_size>1024*1024 or sha256(p)!=expected_manifest_sha:raise ValueError("adapter manifest integrity")
    m=json.loads(p.read_text(encoding="utf-8"))
    schema=m.get("schema")
    if type(schema) is not int or schema not in (1,2) or m.get("base_sha256")!=base_sha or m.get("layout")!="direct_gguf_rows" or not m.get("targets"):raise ValueError("adapter contract")
    payload=0;checked={}
    for key,row in m["targets"].items():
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
            p=root/(key+"."+name+".npy");expected=4*math.prod(shape)
            if p.is_symlink() or p.stat().st_size>expected+4096 or row[name]["bytes"]!=expected or sha256(p)!=row[name]["sha256"]:raise ValueError("adapter tensor integrity")
            x=np.load(p,allow_pickle=False,mmap_mode="r")
            if x.dtype!=np.float32 or x.shape!=shape or not np.isfinite(x).all():raise ValueError("adapter values")
            vals.append(np.array(x,copy=True))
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
