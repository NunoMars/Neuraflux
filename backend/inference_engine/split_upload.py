"""Exact staged CUDA upload from two byte extents (research-only)."""
import numpy as np


def upload_split(gpu,ptr,parts,expected_bytes):
    if type(expected_bytes) is not int or expected_bytes<=0 or len(parts)!=2 or ptr not in gpu.alloc or expected_bytes>gpu.alloc[ptr]:
        raise ValueError('split upload capacity')
    if any(not isinstance(a,np.ndarray) or a.dtype!=np.uint8 or a.ndim!=1 or not a.flags.c_contiguous or a.nbytes<=0 for a in parts):
        raise ValueError('split upload geometry')
    if sum(a.nbytes for a in parts)!=expected_bytes:raise ValueError('split upload extent mismatch')
    gpu.views.pop(ptr,None)
    offset=0
    for a in parts:
        gpu.check(gpu.driver.cuMemcpyHtoD_v2(ptr+offset,a.ctypes.data,a.nbytes))
        offset+=a.nbytes;gpu.h2d+=a.nbytes
    gpu.views[ptr]=expected_bytes
