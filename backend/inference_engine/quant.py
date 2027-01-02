"""Blockwise Q4_0/Q8_0 storage and execution for dense causal model.
Q4_0: 2-byte FP16 scale + 16 packed bytes (low/high halves);
Q8_0: 2-byte FP16 scale + 32 signed bytes. No full-weight FP32 expansion at serving.
"""
from pathlib import Path
import math
import json
import numpy as np
from .runtime import Config, Engine, Placement, sha256, load_manifest

BLOCK=32
STRIDE={"q4_0":18,"q8_0":34,"q6_k":210}
BLOCKS={"q4_0":32,"q8_0":32,"q6_k":256}
ROWS=128


def encoded_shape(shape,kind):
    if kind in ("f32","f16"):return tuple(shape)
    if kind not in STRIDE or len(shape)!=2 or shape[1]%BLOCKS[kind]:
        raise ValueError("unsupported block geometry")
    return (shape[0],shape[1]//BLOCKS[kind],STRIDE[kind])


def encode(w,kind):
    """FP16 positive scales, round-to-nearest; Q4 values in [-8,7]."""
    if len(w.shape)!=2 or w.shape[1]%BLOCK or kind not in ("q4_0","q8_0"):
        raise ValueError("unsupported quantization geometry")
    a=np.asarray(w,dtype=np.float32).reshape(w.shape[0],-1,BLOCK)
    limit=7 if kind=="q4_0" else 127
    scale=(np.max(np.abs(a),axis=-1)/limit).astype("<f2")
    # Ensure subnormal underflow can't divide nonzero blocks by zero.
    bad=(scale==0)&np.any(a!=0,axis=-1)
    scale[bad]=np.nextafter(np.float16(0),np.float16(1))
    if not np.all(np.isfinite(scale)):raise ValueError("nonfinite scale")
    q=np.rint(a/np.where(scale==0,1,scale.astype(np.float32))[...,None])
    q=np.clip(q,-8 if kind=="q4_0" else -127,limit).astype(np.int8)
    out=np.empty(encoded_shape(w.shape,kind),dtype=np.uint8)
    out[...,:2]=scale.view(np.uint8).reshape(*scale.shape,2)
    if kind=="q4_0":
        q=(q+8).astype(np.uint8)
        out[...,2:]=q[...,:16]|(q[...,16:]<<4)
    else:
        out[...,2:]=q.view(np.uint8)
    return out


def decode(a,kind):
    if kind in ("f32","f16"):return np.asarray(a,dtype=np.float32)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[-1]!=STRIDE[kind]:
        raise ValueError("invalid block bytes")
    if kind=="q6_k":
        # 256-value blocks: 128 low nibbles, 64 two-bit planes,
        # 16 signed per-16 scales and one FP16 global scale.
        j=np.arange(256);half=j//128;group=(j%128)//32;lane=j%32
        lo=a[...,half*64+(group%2)*32+lane]
        lo=np.where(group<2,lo&15,lo>>4)
        hi=(a[...,128+half*32+lane]>>(2*group))&3
        q=(lo+(hi<<4)).astype(np.float32)-32
        sc=a[...,192:208].view(np.int8).astype(np.float32)
        d=np.ascontiguousarray(a[...,208:210]).view("<f2").reshape(a.shape[:2]).astype(np.float32)
        if not np.all(np.isfinite(d)):raise ValueError("invalid Q6_K scale")
        return (q*sc[...,j//16]*d[...,None]).reshape(a.shape[0],-1)
    scale=np.ascontiguousarray(a[...,:2]).view("<f2").reshape(a.shape[:2]).astype(np.float32)
    if not np.all(np.isfinite(scale)):raise ValueError("invalid scale")
    q=a[...,2:]
    if kind=="q4_0":
        q=np.concatenate((q&15,q>>4),axis=-1).astype(np.float32)-8
    else:q=q.view(np.int8).astype(np.float32)
    return (q*scale[...,None]).reshape(a.shape[0],-1)


def matvec(a,kind,shape,x):
    result=np.empty(shape[0],dtype=np.float32)
    for i in range(0,shape[0],ROWS):
        result[i:i+ROWS]=decode(a[i:i+ROWS],kind)@x
    return result


def create_quant(root,dest,kind):
    cfg,m=load_manifest(root)
    root,dest=Path(root),Path(dest)
    if kind not in ("q4_0","q8_0","f16"):raise ValueError("unsupported quantization")
    dest.mkdir(exist_ok=False,parents=True)
    spec={};seen={}
    for key,shape in cfg.shapes().items():
        typ=kind if len(shape)==2 and (kind=="f16" or shape[1]%BLOCK==0) else "f32"
        ident=(m["tensors"][key]["sha256"],typ)
        if ident not in seen:
            w=np.load(root/(key+".npy"),allow_pickle=False,mmap_mode="r")
            file=key+".npy"
            a=w if typ=="f32" else (np.asarray(w,dtype=np.float16) if typ=="f16" else encode(w,typ))
            if typ=="f16" and not np.all(np.isfinite(a)):raise ValueError("nonfinite FP16 export")
            np.save(dest/file,a,allow_pickle=False)
            seen[ident]=(file,sha256(dest/file),a.nbytes)
        file,digest,n=seen[ident]
        spec[key]={"file":file,"sha256":digest,"bytes":n,"shape":list(shape),"kind":typ}
        if 'w' in locals():del w,a
    out={"schema":1,"architecture":"dense_rope_gqa_swiglu_quant",
         "source_manifest_sha256":sha256(root/"manifest.json"),"config":vars(cfg),"tensors":spec}
    (dest/"manifest.json").write_text(json.dumps(out,sort_keys=True),encoding="utf-8")
    return out


def open_quant(root):
    root=Path(root)
    m=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if m["schema"]!=1 or m["architecture"]!="dense_rope_gqa_swiglu_quant":raise ValueError("unsupported quant manifest")
    cfg=Config(**m["config"])
    if set(m["tensors"])!=set(cfg.shapes()):raise ValueError("tensor set mismatch")
    checked={}
    for key,shape in cfg.shapes().items():
        r=m["tensors"][key];file=r["file"]
        if file not in {k+".npy" for k in cfg.shapes()} or r["shape"]!=list(shape):
            raise ValueError("invalid quant manifest entry")
        p=root/file
        if key.endswith("norm") and r["kind"]!="f32":raise ValueError("norm must be FP32")
        if file not in checked:checked[file]=sha256(p)
        if p.is_symlink() or checked[file]!=r["sha256"]:raise ValueError("quant tensor sha failure")
        a=np.load(p,mmap_mode="r",allow_pickle=False)
        if a.shape!=encoded_shape(shape,r["kind"]) or a.nbytes!=r["bytes"] or a.dtype!=np.dtype({"f32":"float32","f16":"float16"}.get(r["kind"],"uint8")) or not a.flags.c_contiguous:
            raise ValueError("quant tensor shape or size")
        del a
    return cfg,m


def single_prefill_reservation(cfg,rows):
    if type(rows) is not int or rows not in (4,8,16):raise ValueError("single prefill block must be 4, 8 or qualified 16")
    return (rows-4)*4*(32*max(cfg.ffn,cfg.width,cfg.vocab)+4*cfg.heads*cfg.context)


def quant_plan(cfg,m,ram_budget,gpu_budget,*,staging=0,extra_work=0):
    if any(type(x) is not int or x<0 for x in (ram_budget,gpu_budget,staging,extra_work)):
        raise ValueError("invalid budget")
    sizes={k:r["bytes"] for k,r in m["tensors"].items()}
    # Only one full ENCODED tensor is staged, and one 128-row decode tile.
    maxwidth=max(cfg.width,cfg.ffn)
    work=cfg.kv_bytes+max(sizes.values())+4*(8*ROWS*maxwidth+32*max(cfg.ffn,cfg.width,cfg.vocab)+4*cfg.heads*cfg.context)
    scratch=4*(max(cfg.ffn,cfg.width,cfg.vocab)+maxwidth)
    work+=extra_work
    scratch+=staging
    if staging and gpu_budget<scratch:raise MemoryError("GPU staging budget")
    if ram_budget<work:raise MemoryError("quant working budget")
    left=ram_budget-work;gpu_left=max(0,gpu_budget-scratch)
    tiers={}
    for k,n in sizes.items():
        gpu_ok=len(cfg.shapes()[k])==2 and k!="embed"
        if gpu_ok and n<=gpu_left and gpu_budget>=scratch:
            tiers[k]="gpu";gpu_left-=n
        elif n<=left:tiers[k]="ram";left-=n
        else:tiers[k]="disk"
    footprint={t:sum(sizes[k] for k,v in tiers.items() if v==t) for t in ("ram","gpu","disk")}
    return Placement(tiers,footprint["ram"],footprint["gpu"],footprint["disk"],work,scratch if footprint["gpu"] or staging else 0)


class _Embedding:
    def __init__(self,engine):self.engine=engine
    def __getitem__(self,token):
        e=self.engine;key="embed"
        if key in e.ram:a=e.ram[key][token:token+1]
        else:
            a=e._load_encoded(key,mapped=True,row=token)
            e.read_bytes+=a.nbytes;e.disk_reads+=1
        return decode(a,e.manifest["tensors"][key]["kind"])[0].copy()


class QuantEngine(Engine):
    """Reuses proven transformer math, separate encoded storage and kernels."""
    def __init__(self,root,*,ram_budget,gpu_budget=0,gpu=None,stream_gpu=False,extra_work=0,single_prefill_rows=4):
        self.root=Path(root);self.cfg,self.manifest=self._open(root);self.single_prefill_rows=single_prefill_rows;self.single_prefill_extra=single_prefill_reservation(self.cfg,single_prefill_rows)
        self.staging_bytes=max(r["bytes"] for k,r in self.manifest["tensors"].items() if len(r["shape"])==2 and k!="embed") if stream_gpu else 0
        elastic=getattr(self,"_elastic_plan",None)
        if elastic is not None:
            if not stream_gpu or elastic.slot_bytes not in (elastic.stage_bytes,2*elastic.stage_bytes):raise ValueError("elastic stage engine contract")
            self.staging_bytes=elastic.slot_bytes
        self.stream_ptr=None;self.stream_ptr2=None;self.stream_ops=0;self.stream_bytes=0
        self.stage_slot_bytes=self.staging_bytes if elastic is None else elastic.stage_bytes
        self.plan=self._plan(ram_budget,gpu_budget,extra_work)
        if (self.plan.gpu_weights or self.staging_bytes) and gpu is None:raise ValueError("GPU plan missing backend")
        self.gpu=gpu;self.packed_tier=None;self.selective_embed=False;self.reuse_cuda_scratch=True;self.cpu_q4_block=False;self.cpu_q4_ops=0
        self.ram={};self.device={};self.closed=False;self.read_bytes=self.disk_reads=self.cpu_ops=self.gpu_ops=0
        c=self.cfg
        try:
            self.kv=np.zeros((2,c.layers,c.context,c.kv_heads,c.head_dim),np.float32)
            for key,tier in self.plan.tiers.items():
                if tier=="ram":self.ram[key]=self._read(key)
                elif tier=="gpu":
                    a=self._read(key);self.device[key]=gpu.upload(a);del a
            if self.plan.gpu_weights or self.staging_bytes:gpu.prepare_scratch(max(c.ffn,c.width),max(c.ffn,c.width,c.vocab))
            if self.staging_bytes:
                self.stream_ptr=gpu.malloc(self.stage_slot_bytes)
                if self.staging_bytes==2*self.stage_slot_bytes:self.stream_ptr2=gpu.malloc(self.stage_slot_bytes)
            self.reset()
        except BaseException:self.close();raise

    def _plan(self,ram_budget,gpu_budget,extra_work):
        elastic=getattr(self,"_elastic_plan",None)
        if elastic is not None:
            from .packed import align,ALIGN
            result=elastic.placement
            if result.host_working_upper+result.ram_weights>ram_budget or result.gpu_scratch+result.gpu_weights>gpu_budget or extra_work>2*align(elastic.direct_bytes+ALIGN):raise MemoryError("elastic allocation bound")
            return result
        return quant_plan(self.cfg,self.manifest,ram_budget,gpu_budget,staging=self.staging_bytes,extra_work=extra_work+self.single_prefill_extra)

    def _open(self,root):return open_quant(root)

    def _load_encoded(self,key,*,mapped=False,row=None):
        a=np.load(self.root/self.manifest["tensors"][key]["file"],mmap_mode="r" if mapped else None,allow_pickle=False)
        return np.array(a[row:row+1],copy=True) if row is not None else a

    def close(self):
        super().close()
        if self.stream_ptr is not None:
            self.gpu.free(self.stream_ptr);self.stream_ptr=None
        if self.stream_ptr2 is not None:
            self.gpu.free(self.stream_ptr2);self.stream_ptr2=None

    def _read(self,key):
        a=self._load_encoded(key)
        self.read_bytes+=a.nbytes;self.disk_reads+=1
        return a

    def weight(self,key):
        if key=="embed":return _Embedding(self)
        if self.manifest["tensors"][key]["kind"]!="f32":raise ValueError("matrix must use matvec")
        return self.ram[key] if key in self.ram else self._read(key)

    def _cpu_matvec(self,a,typ,shape,v):
        if self.cpu_q4_block and typ=="q4_0":
            from .q4_block_cpu import q4_matvec_block
            self.cpu_q4_ops+=1
            return q4_matvec_block(a,shape,v)
        return matvec(a,typ,shape,v)

    def mv(self,key,v):
        typ=self.manifest["tensors"][key]["kind"];shape=self.cfg.shapes()[key]
        if key in self.device:
            self.gpu_ops+=1
            if typ=="f32":return self.gpu.matvec(self.device[key],shape,v)
            return self.gpu.quant_matvec(self.device[key],shape,v,typ)
        if self.stream_ptr is not None:
            if key in self.ram:a=self.ram[key]
            else:
                a=self._load_encoded(key,mapped=True);self.read_bytes+=a.nbytes;self.disk_reads+=1
            self.gpu.upload_into(self.stream_ptr,a);self.stream_ops+=1;self.stream_bytes+=a.nbytes;self.gpu_ops+=1
            if typ=="f32":return self.gpu.matvec(self.stream_ptr,shape,v)
            return self.gpu.quant_matvec(self.stream_ptr,shape,v,typ)
        self.cpu_ops+=1
        if key in self.ram:a=self.ram[key]
        else:
            # File-backed encoded matrices; decode only one row tile. OS cache may serve pages.
            a=self._load_encoded(key,mapped=True)
            self.read_bytes+=a.nbytes;self.disk_reads+=1
        return self._cpu_matvec(a,typ,shape,v)






    def batch_mv(self,key,rows):
        """One matrix admission/weight transfer for up to four causal positions.
        Keep identical per-row kernels initially; do not claim GEMM speed yet.
        """
        typ=self.manifest["tensors"][key]["kind"];shape=self.cfg.shapes()[key]
        ptr=self.device.get(key)
        if ptr is None and self.stream_ptr is not None:
            if key in self.ram:a=self.ram[key]
            else:
                a=self._load_encoded(key,mapped=True);self.read_bytes+=a.nbytes;self.disk_reads+=1
            self.gpu.upload_into(self.stream_ptr,a)
            self.stream_ops+=1;self.stream_bytes+=a.nbytes
            ptr=self.stream_ptr
        if ptr is not None:
            self.gpu_ops+=len(rows)
            if typ=="f32":return np.array([self.gpu.matvec(ptr,shape,v) for v in rows])
            return np.array([self.gpu.quant_matvec(ptr,shape,v,typ) for v in rows])
        self.cpu_ops+=len(rows)
        if key in self.ram:a=self.ram[key]
        else:
            a=self._load_encoded(key,mapped=True);self.read_bytes+=a.nbytes;self.disk_reads+=1
        return np.array([self._cpu_matvec(a,typ,shape,v) for v in rows])

    def batch_step(self,tokens):
        """Causal block of at most 4 token positions; exact per-row arithmetic.
        KV slots past self.pos cannot be observed. File/PCIe weight transfer
        amortized over the block, not over output count. No speculative guesses.
        """
        if self.closed or not 1<=len(tokens)<=self.single_prefill_rows or self.pos+len(tokens)>self.cfg.context:
            raise ValueError("invalid bounded batch")
        if any(type(t) is not int or not 0<=t<self.cfg.vocab for t in tokens):
            raise ValueError("invalid batch token")
        start=self.pos;n=len(tokens)
        logits=self._batch_logits(tokens,range(start,start+n),[self.kv]*n)
        self.pos+=n
        return logits

    def prefill_step(self,tokens,*,last):
        """Commit causal KV, producing only the final prompt logit when needed."""
        if type(last) is not bool or self.closed or not 1<=len(tokens)<=self.single_prefill_rows or self.pos+len(tokens)>self.cfg.context:
            raise ValueError("invalid bounded prefill")
        if any(type(t) is not int or not 0<=t<self.cfg.vocab for t in tokens):
            raise ValueError("invalid prefill token")
        n=len(tokens);start=self.pos
        logits=self._batch_logits(tokens,range(start,start+n),[self.kv]*n,prefill_head="last" if last else "skip")
        self.pos+=n
        return logits[0] if last else None

    def batch_project(self,keys,x):
        return tuple(self.batch_mv(key,x) for key in keys)

    def _batch_logits(self,tokens,positions,caches,*,observe_hidden=None,prefill_head="all",tree=None):
        """Shared calculation; each row reads exclusively its assigned causal KV."""
        c=self.cfg;n=len(tokens)
        v=np.array([self.weight("embed")[t].copy() for t in tokens],dtype=np.float32)
        for i in range(c.layers):
            b=f"b{i}."
            w=self.weight(b+"attn_norm")
            x=np.array([self.rms(z,w) for z in v])
            q0,k0,val0=self.batch_project((b+"q",b+"k",b+"v"),x)
            q=q0.reshape(n,c.heads,c.head_dim)
            k=k0.reshape(n,c.kv_heads,c.head_dim)
            val=val0.reshape(n,c.kv_heads,c.head_dim)
            attended=np.empty_like(q)
            if tree is not None:
                ancestors,node_kv,layer_scratch,base=tree
                layer_scratch[:,:base]=self.kv[:,i,:base]
            for j in range(n):
                p=positions[j]
                q[j]=self.rope(q[j],p)
                k[j]=self.rope(k[j],p)
                if tree is None:
                    kv=caches[j]
                    kv[0,i,p]=k[j];kv[1,i,p]=val[j]
                    keys=kv[0,i,:p+1];values=kv[1,i,:p+1]
                else:
                    node_kv[0,i,j]=k[j];node_kv[1,i,j]=val[j]
                    for slot,node in enumerate(ancestors[j],start=base):
                        layer_scratch[:,slot]=node_kv[:,i,node]
                    keys=layer_scratch[0,:p+1];values=layer_scratch[1,:p+1]
                for h in range(c.heads):
                    g=h//(c.heads//c.kv_heads)
                    scores=(keys[:,g]@q[j,h])*np.float32(c.head_dim**-0.5)
                    scores=np.exp(scores-scores.max());scores/=scores.sum()
                    attended[j,h]=scores@values[:,g]
            v+=self.batch_mv(b+"o",attended.reshape(n,-1))
            w=self.weight(b+"ffn_norm")
            x=np.array([self.rms(z,w) for z in v])
            gate,up=self.batch_project((b+"gate",b+"up"),x)
            gate=gate/(1+np.exp(-np.clip(gate,-80,80)))
            v+=self.batch_mv(b+"down",gate*up)
            if observe_hidden is not None:observe_hidden(i+1,v)
        if prefill_head=="skip":
            if not np.all(np.isfinite(v)):raise FloatingPointError("invalid prefill hidden state")
            return None
        if prefill_head=="last":
            if not np.all(np.isfinite(v)):raise FloatingPointError("invalid prefill hidden state")
            v=v[-1:]
        elif prefill_head!="all":raise ValueError("invalid prefill head")
        w=self.weight("norm")
        logits=self.batch_mv("head",np.array([self.rms(z,w) for z in v]))
        if not np.all(np.isfinite(logits)):raise FloatingPointError("invalid batch logits")
        return logits

    def rewind(self,position):
        """Logical KV rollback. Later slots are no longer reachable; before
        advancing they are overwritten. Only within current committed prefix."""
        if type(position) is not int or not 0<=position<=self.pos:raise ValueError("invalid rollback")
        self.pos=position

    def generate_batch_prefill(self,prompt,count):
        import time
        if not prompt or type(count) is not int or count<1 or len(prompt)+count-1>self.cfg.context:
            raise ValueError("invalid generation length")
        self.reset();start=time.perf_counter()
        for i in range(0,len(prompt),4):logits=self.batch_step(prompt[i:i+4])[-1]
        prefill_s=time.perf_counter()-start;ids=[];trace=[]
        for j in range(count):
            trace.append(logits.copy());ids.append(int(logits.argmax()))
            if j+1<count:logits=self.step(ids[-1])
        return ids,np.array(trace),time.perf_counter()-start,prefill_s


