"""Bounded GGUF v2/v3 little-endian header parser for dense Llama import.
No model execution. Unknown tensor encodings/architectures are refused.
"""
from pathlib import Path
import math
import struct
import json
import numpy as np
from .runtime import Config, sha256
from .quant import encoded_shape

TYPES={0:"f32",1:"f16",2:"q4_0",8:"q8_0",14:"q6_k"}
METATYPES={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}


TOKENIZER_FIELDS=frozenset(('tokenizer.ggml.model','tokenizer.ggml.pre','tokenizer.ggml.tokens',
    'tokenizer.ggml.scores','tokenizer.ggml.token_type','tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id',
    'tokenizer.ggml.unknown_token_id','tokenizer.ggml.add_bos_token','tokenizer.ggml.add_eos_token',
    'tokenizer.ggml.add_space_prefix','tokenizer.ggml.remove_extra_whitespaces'))

def parse(path,*,include_tokenizer=False,include_chat_template=False):
    path=Path(path);size=path.stat().st_size
    with path.open("rb") as f:
        def read(n):
            if n<0 or f.tell()+n>min(size,32*1024**2):raise ValueError("header bounds")
            data=f.read(n)
            if len(data)!=n:raise ValueError("truncated header")
            return data
        def num(t):return struct.unpack("<"+t,read(struct.calcsize("<"+t)))[0]
        def st(ret=True):
            n=num("Q")
            if n>16*1024**2:raise ValueError("oversized string")
            b=read(n)
            return b.decode("utf-8") if ret else None
        def value(t,ret=True,retain_array=False):
            if t in METATYPES:return num(METATYPES[t])
            if t==8:return st(ret)
            if t==9:
                elem,cnt=num("I"),num("Q")
                if cnt>2_000_000 or elem==9:raise ValueError("invalid array")
                if retain_array:
                    if cnt>131072:raise ValueError("tokenizer array limit")
                    if elem in METATYPES:
                        fmt="<"+METATYPES[elem];blob=read(struct.calcsize(fmt)*cnt)
                        vals=[r[0] for r in struct.iter_unpack(fmt,blob)]
                    elif elem==8:vals=[st() for _ in range(cnt)]
                    else:raise ValueError("unsupported tokenizer array")
                    return {"count":cnt,"element_type":elem,"values":vals}
                if elem in METATYPES:read(struct.calcsize("<"+METATYPES[elem])*cnt)
                elif elem==8:
                    for _ in range(cnt):st(False)
                else:raise ValueError("unsupported array")
                return {"count":cnt}
            raise ValueError("unknown metadata type")
        if read(4)!=b"GGUF":raise ValueError("magic")
        version=num("I")
        if version not in (2,3):raise ValueError("unsupported GGUF version")
        nt,nm=num("Q"),num("Q")
        if not (0<nt<10000 and 0<nm<10000):raise ValueError("header counts")
        metadata={}
        for _ in range(nm):
            k,t=st(),num("I")
            if k in metadata:raise ValueError("duplicate metadata")
            retain=include_tokenizer and k in TOKENIZER_FIELDS
            template=include_chat_template and k=="tokenizer.chat_template" and t==8
            v=value(t,ret=retain or template or not k.startswith("tokenizer."),retain_array=retain)
            metadata[k]=v
        tensors={}
        for _ in range(nt):
            name,n=st(),num("I")
            if name in tensors or not 1<=n<=4:raise ValueError("tensor metadata")
            shape=tuple(reversed([num("Q") for _ in range(n)]))
            typ,offset=num("I"),num("Q")
            tensors[name]={"shape":shape,"type_id":typ,"offset":offset}
        align=metadata.get("general.alignment",32)
        if type(align) is not int or align<=0 or align>4096 or align&(align-1):raise ValueError("invalid alignment")
        data=(f.tell()+align-1)//align*align
    return dict(version=version,metadata=metadata,tensors=tensors,data_offset=data,size=size,alignment=align)


def config_from_header(parsed,context):
    m=parsed["metadata"]
    if m.get("general.architecture")!="llama":raise ValueError("not dense Llama")
    if any(k in m for k in ("llama.rope.scaling.type","llama.expert_count","llama.attention.sliding_window")):raise ValueError("unsupported extra architecture features")
    if context>m["llama.context_length"]:raise ValueError("context exceeds model")
    c=Config(m["tokenizer.ggml.tokens"]["count"],m["llama.embedding_length"],m["llama.block_count"],
          m["llama.attention.head_count"],m.get("llama.attention.head_count_kv",m["llama.attention.head_count"]),
          m["llama.feed_forward_length"],context,m.get("llama.rope.freq_base",10000.0),m["llama.attention.layer_norm_rms_epsilon"])
    if m.get("llama.rope.dimension_count",c.head_dim)!=c.head_dim:raise ValueError("partial RoPE unsupported")
    return c


def mapping(cfg):
    names={"embed":"token_embd.weight","norm":"output_norm.weight","head":"output.weight"}
    for i in range(cfg.layers):
        for k,v in {"attn_norm":"attn_norm","q":"attn_q","k":"attn_k","v":"attn_v",
                    "o":"attn_output","ffn_norm":"ffn_norm","gate":"ffn_gate","up":"ffn_up","down":"ffn_down"}.items():
            names[f"b{i}.{k}"]=f"blk.{i}.{v}.weight"
    return names


def import_gguf(path,dest,*,expected_sha,context=128):
    path,dest=Path(path),Path(dest)
    if sha256(path)!=expected_sha:raise ValueError("GGUF artifact SHA")
    h=parse(path);cfg=config_from_header(h,context)
    names=mapping(cfg)
    if names["head"] not in h["tensors"]:names["head"]=names["embed"]
    if set(names.values())!=set(h["tensors"]):raise ValueError("unexpected GGUF tensor set")
    regions=[];spec={}
    for key,source in names.items():
        t=h["tensors"][source];shape=cfg.shapes()[key];kind=TYPES.get(t["type_id"])
        if t["shape"]!=shape or kind is None:raise ValueError(f"unsupported tensor {source}: {t}")
        if kind=="f16":n=math.prod(shape)*2
        elif kind=="f32":n=math.prod(shape)*4
        else:n=math.prod(encoded_shape(shape,kind))
        off=h["data_offset"]+t["offset"]
        if off%h["alignment"] or off+n>h["size"]:raise ValueError("invalid tensor extent")
        regions.append((off,off+n,source))
    regions=sorted(set(regions))
    if any(a[1]>b[0] for a,b in zip(regions,regions[1:])):raise ValueError("overlapping tensors")
    dest.mkdir(exist_ok=False,parents=True)
    written={}
    for key,source in names.items():
        t=h["tensors"][source];kind=TYPES[t["type_id"]];shape=t["shape"]
        if source not in written:
            off=h["data_offset"]+t["offset"]
            if kind in ("f32","f16"):
                a=np.memmap(path,dtype="<f4" if kind=="f32" else "<f2",mode="r",offset=off,shape=shape)
                if key.endswith("norm"):
                    a=np.asarray(a,dtype=np.float32);kind="f32"
            else:
                a=np.memmap(path,dtype=np.uint8,mode="r",offset=off,shape=encoded_shape(shape,kind))
            if key.endswith(".q") or key.endswith(".k"):
                # GGUF Llama converter stores interleaved RoPE row order;
                # restore split-half convention by row permutation only.
                heads=cfg.heads if key.endswith(".q") else cfg.kv_heads
                rows=a.reshape(heads,cfg.head_dim,*a.shape[1:])
                a=np.concatenate((rows[:,::2],rows[:,1::2]),axis=1).reshape(a.shape)
            file=key+".npy";np.save(dest/file,a,allow_pickle=False)
            written[source]=(file,sha256(dest/file),a.nbytes,kind)
            del a
        file,digest,n,kind=written[source]
        spec[key]={"file":file,"sha256":digest,"bytes":n,"shape":list(shape),"kind":kind}
    m={"schema":1,"architecture":"dense_rope_gqa_swiglu_quant","config":vars(cfg),
       "origin":"GGUF same-byte quantized import","source_sha256":expected_sha,"tensors":spec}
    (dest/"manifest.json").write_text(json.dumps(m,sort_keys=True),encoding="utf-8")
    return m



