"""Opt-in Q4_0 CPU block dot; avoids full row-tile dequantization.
Mathematically equivalent, with a different float32 accumulation order.
"""
import numpy as np
from .quant import encoded_shape

def q4_matvec_block(a,shape,x):
    if a.dtype!=np.uint8 or a.shape!=encoded_shape(shape,"q4_0") or x.shape!=(shape[1],):raise ValueError("geometry")
    y=np.empty(shape[0],np.float32);xb=np.asarray(x,dtype=np.float32).reshape(-1,32)
    center=8*np.sum(xb,axis=-1,dtype=np.float32)
    for i in range(0,shape[0],128):
        b=a[i:i+128];scale=np.ascontiguousarray(b[...,:2]).view("<f2").reshape(b.shape[:2]).astype(np.float32)
        if not np.all(np.isfinite(scale)):raise ValueError("invalid scale")
        q=b[...,2:]
        dots=np.einsum("rbi,bi->rb",q&15,xb[:,:16],dtype=np.float32,optimize=False)+np.einsum("rbi,bi->rb",q>>4,xb[:,16:],dtype=np.float32,optimize=False)-center
        y[i:i+128]=np.sum(dots*scale,axis=-1,dtype=np.float32)
    return y
