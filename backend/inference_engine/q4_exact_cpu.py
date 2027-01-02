"""Pinned native exact CPU projection: read-only Q4 input, fixed disjoint row workers."""
import ctypes as C
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
class ExactQ4CPU:
    def __init__(self,path,digest,threads=6):
        from numpy._core._multiarray_umath import __cpu_features__
        if not all(__cpu_features__.get(k,False) for k in ("AVX2","F16C")):raise ValueError("AVX2/F16C required")
        if type(threads) is not int or not 1<=threads<=16:raise ValueError("worker count")
        p=Path(path).resolve(strict=True)
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:raise ValueError("unverified native library")
        self.lib=C.CDLL(str(p));self.fn=self.lib.neuraflux_q4_exact_rows
        self.fn.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int];self.fn.restype=C.c_int
        self.threads=threads;self.pool=ThreadPoolExecutor(max_workers=threads,thread_name_prefix="neuraflux-avx2")
    def mv(self,q,shape,x):
        rows,n=shape
        if n%32 or not q.flags.c_contiguous or q.dtype!=np.uint8 or q.nbytes!=rows*(n//32)*18:raise ValueError("Q4 geometry")
        x=np.ascontiguousarray(x,dtype=np.float32)
        if x.shape!=(n,) or not np.all(np.isfinite(x)):raise ValueError("Q4 activation")
        y=np.empty(rows,np.float32)
        def run(first,end):
            if self.fn(q.ctypes.data,x.ctypes.data,y.ctypes.data,rows,n,first,end):raise RuntimeError("native exact Q4")
        futures=[self.pool.submit(run,rows*i//self.threads,rows*(i+1)//self.threads) for i in range(self.threads)]
        for f in futures:f.result()
        if not np.all(np.isfinite(y)):raise ValueError("nonfinite native Q4")
        return y
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
