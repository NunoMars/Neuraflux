"""Aligned pack and Windows uncached model file tier with one-ahead prefetch.
Windows cache bypass is not proof of NAND I/O; controller caches may remain.
Only read private regular packed model files; no raw disk access or cache flush.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import hashlib
import json
import math
import os
import time
import numpy as np
from .runtime import load_manifest, sha256

ALIGN=4096


def align(n):
    return (n+ALIGN-1)//ALIGN*ALIGN


def pack(root, dest):
    root,dest=Path(root),Path(dest)
    cfg,source=load_manifest(root)
    dest.mkdir(parents=True,exist_ok=False)
    index={}
    seen={}
    with (dest/"weights.pack").open("xb") as f:
        for key in cfg.shapes():
            meta=source["tensors"][key]
            # .npy hash includes shape and actual bytes. Only exact aliases deduplicate.
            digest=meta["sha256"]
            if digest in seen:
                offset,payload_hash=seen[digest]
            else:
                a=np.load(root/(key+".npy"),allow_pickle=False)
                offset=f.tell()
                if offset%ALIGN:raise AssertionError("unaligned writer")
                payload=a.tobytes(order="C")
                payload_hash=hashlib.sha256(payload).hexdigest()
                f.write(payload)
                f.write(b"\0"*(align(len(payload))-len(payload)))
                seen[digest]=(offset,payload_hash)
            index[key]={"offset":offset,"bytes":meta["bytes"],"shape":meta["shape"],
                        "source_sha256":digest,"payload_sha256":payload_hash}
        f.flush();os.fsync(f.fileno())
    path=dest/"weights.pack"
    out={"schema":1,"alignment":ALIGN,"source_manifest_sha256":sha256(root/"manifest.json"),
         "pack_sha256":sha256(path),"pack_bytes":path.stat().st_size,"index":index}
    (dest/"pack.json").write_text(json.dumps(out,sort_keys=True),encoding="utf-8")
    return out


class DirectFile:
    """Single read-only handle and aligned reusable buffer. Single reader thread."""
    def __init__(self,path,capacity,*,allow_tail=False):
        k=C.WinDLL("kernel32",use_last_error=True)
        self.k=k
        self.allow_tail=allow_tail
        self.file_size=Path(path).stat().st_size
        P=C.c_void_p; D=C.c_uint32
        signatures={
            "CreateFileW":([C.c_wchar_p,D,D,P,D,D,P],P),
            "VirtualAlloc":([P,C.c_size_t,D,D],P),
            "VirtualFree":([P,C.c_size_t,D],C.c_int),
            "SetFilePointerEx":([P,C.c_longlong,C.POINTER(C.c_longlong),D],C.c_int),
            "ReadFile":([P,P,D,C.POINTER(D),P],C.c_int),
            "CloseHandle":([P],C.c_int)}
        for name,(args,result) in signatures.items():
            f=getattr(k,name);f.argtypes=args;f.restype=result
        self.handle=None;self.buffer=None
        try:
            self.handle=k.CreateFileW(str(Path(path).resolve()),0x80000000,1,None,3,0x20000000,None)
            if self.handle==C.c_void_p(-1).value: self.handle=None;raise C.WinError(C.get_last_error())
            self.capacity=align(capacity)
            self.buffer=k.VirtualAlloc(None,self.capacity,0x3000,0x04)
            if not self.buffer:raise C.WinError(C.get_last_error())
            if self.buffer%ALIGN:raise RuntimeError("buffer alignment")
        except BaseException:self.close();raise
        self.os_bytes=0;self.calls=0;self.read_s=0.0
    def read(self,offset,n):
        if offset<0 or n<=0:raise ValueError("invalid range")
        start=offset//ALIGN*ALIGN;delta=offset-start;size=align(delta+n)
        if size>self.capacity:raise MemoryError("uncached read buffer capacity")
        t=time.perf_counter()
        if not self.k.SetFilePointerEx(self.handle,start,None,0):raise C.WinError(C.get_last_error())
        got=C.c_uint32()
        if not self.k.ReadFile(self.handle,self.buffer,size,C.byref(got),None):raise C.WinError(C.get_last_error())
        if got.value!=size and not (self.allow_tail and start+size>self.file_size and got.value>=delta+n and start+got.value==self.file_size):raise IOError("short uncached read")
        self.os_bytes+=got.value;self.calls+=1;self.read_s+=time.perf_counter()-t
        return C.string_at(self.buffer+delta,n)
    def close(self):
        if self.buffer:self.k.VirtualFree(self.buffer,0,0x8000);self.buffer=None
        if self.handle:self.k.CloseHandle(self.handle);self.handle=None


class PackedTier:
    """Synchronous or one-ahead pipeline. One worker max, no next-token leak."""
    def __init__(self,src,dest,*,direct,prefetch):
        self.src=Path(src);self.dest=Path(dest)
        self.m=json.loads((self.dest/"pack.json").read_text(encoding="utf-8"))
        self.source=json.loads((self.src/"manifest.json").read_text(encoding="utf-8"))
        self.path=self.dest/"weights.pack"
        idx=self.m["index"]
        if self.m["schema"]!=1 or self.m["alignment"]!=ALIGN or self.m["source_manifest_sha256"]!=sha256(self.src/"manifest.json") or sha256(self.path)!=self.m["pack_sha256"]:
            raise ValueError("packed artifact integrity")
        if self.path.stat().st_size!=self.m["pack_bytes"] or set(idx)!=set(self.source["tensors"]):
            raise ValueError("packed index identity")
        # Validate offsets, shape and exact payloads against source, not only self-signed index.
        with self.path.open("rb") as f:
            for key,meta in idx.items():
                source_meta=self.source["tensors"][key];off,n=meta["offset"],meta["bytes"]
                if meta["shape"]!=source_meta["shape"] or n!=source_meta["bytes"] or meta["source_sha256"]!=source_meta["sha256"] or off<0 or off%ALIGN or off+align(n)>self.path.stat().st_size:
                    raise ValueError("packed index geometry")
                f.seek(off);raw=f.read(n)
                # Compare payload to verified .npy tensor, including byte order.
                a=np.load(self.src/(key+".npy"),allow_pickle=False)
                digest=hashlib.sha256(raw).hexdigest()
                if digest!=meta["payload_sha256"] or digest!=hashlib.sha256(a.tobytes(order="C")).hexdigest():
                    raise ValueError("packed payload differs from source")
        self.reader=DirectFile(self.path,max(v["bytes"] for v in idx.values())+ALIGN) if direct else None
        self.handle=None if direct else self.path.open("rb",buffering=0)
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="nvme-prefetch") if prefetch else None
        self.queue=[];self.future=None;self.logical_bytes=0;self.os_bytes=0;self.calls=0;self.wait_s=0.;self.read_s=0.
    def configure(self,placement):
        self.sequence=[key for key,v in placement.tiers.items() if v=="disk"]
    def begin(self,token):
        if self.queue or self.future is not None:raise RuntimeError("previous token incomplete")
        self.queue=[(k,token if k=="embed" else None) for k in self.sequence]
        self._schedule()
    def _schedule(self):
        if self.executor and self.queue:
            self.future=self.executor.submit(self._load,*self.queue[0])
    def _load(self,key,row):
        r=self.m["index"][key];off,n,shape=r["offset"],r["bytes"],r["shape"]
        if row is not None:
            if key!="embed" or not 0<=row<shape[0]:raise ValueError("invalid embedding row")
            n=shape[1]*4;off+=row*n;shape=[shape[1]]
        t=time.perf_counter()
        if self.reader:raw=self.reader.read(off,n)
        else:
            self.handle.seek(off);raw=self.handle.read(n)
            if len(raw)!=n:raise IOError("short packed read")
            self.os_bytes+=n
        self.read_s+=time.perf_counter()-t
        self.logical_bytes+=n;self.calls+=1
        return np.frombuffer(raw,dtype="<f4").reshape(shape)
    def get(self,key,row=None):
        if not self.queue or self.queue[0]!=(key,row):raise RuntimeError("file-tier schedule divergence")
        start=time.perf_counter()
        a=self.future.result() if self.future is not None else self._load(key,row)
        self.wait_s+=time.perf_counter()-start
        self.queue.pop(0);self.future=None;self._schedule()
        return a
    def end(self):
        if self.queue or self.future is not None:raise RuntimeError("file-tier schedule incomplete")
    def stats(self):
        return dict(logical_bytes=self.logical_bytes,os_read_bytes=self.reader.os_bytes if self.reader else self.os_bytes,
                    calls=self.calls,read_s=self.read_s,wait_s=self.wait_s,uncached=bool(self.reader),
                    reserved_buffer_bytes=self.reader.capacity if self.reader else 0)
    def close(self):
        if self.executor:self.executor.shutdown(wait=True,cancel_futures=True)
        if self.reader:self.reader.close()
        if self.handle:self.handle.close()


