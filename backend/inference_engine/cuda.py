"""Tiny own CUDA matvec kernel; uses NVIDIA driver + NVRTC, not Magnitude.
FP32, no tensor cores, no quantization; single-thread host and synchronous.
"""
import ctypes as C
import os
from pathlib import Path
import numpy as np

KERNEL = b"""
extern "C" __global__ void nv_mv(const float *w, const float *x, float *y, int n) {
    __shared__ float sum[128];
    int row = blockIdx.x, t = threadIdx.x;
    float s = 0.0f;
    for(int col=t; col<n; col+=128) s += w[(long long)row*n+col]*x[col];
    sum[t]=s; __syncthreads();
    for(int k=64;k>0;k/=2) { if(t<k) sum[t]+=sum[t+k]; __syncthreads(); }
    if(t==0) y[row]=sum[0];
}
"""
P=C.c_void_p
U=C.c_uint64
I=C.c_int
Z=C.c_size_t
PP=C.POINTER(P)


class Cuda:
    def __init__(self, nvrtc_path, *, max_bytes, reserve_bytes=512*1024**2, ordinal=0):
        self.max = max_bytes
        self.reserve = reserve_bytes
        if type(max_bytes) is not int or max_bytes <= 0 or reserve_bytes < 0:
            raise ValueError("invalid CUDA cap")
        self.alloc = {}
        self.views = {}
        self.scratch = None
        self.used = self.peak = self.h2d = self.d2h = self.calls = 0
        self.ctx = P()
        self.module = P()
        self.fn = P()
        self.driver = C.WinDLL("nvcuda.dll")
        self.dll_dir = os.add_dll_directory(str(Path(nvrtc_path).resolve().parent))
        try:
            runtime = Path(nvrtc_path).resolve().parent
            # NVRTC itself calls LoadLibrary for its matching builtins; CPython's
            # add_dll_directory alone did not reach that internal search.
            builtins = list(runtime.glob("nvrtc-builtins64_*.dll"))
            if len(builtins) != 1:
                raise RuntimeError("NVRTC builtins missing or ambiguous")
            self.builtins = C.WinDLL(str(builtins[0]))
            self.rtc = C.WinDLL(str(Path(nvrtc_path).resolve()))
            self._bind()
            self.check(self.driver.cuInit(0))
            dev=I()
            self.check(self.driver.cuDeviceGet(C.byref(dev), ordinal))
            major,minor=I(),I()
            self.check(self.driver.cuDeviceGetAttribute(C.byref(major),75,dev))
            self.check(self.driver.cuDeviceGetAttribute(C.byref(minor),76,dev))
            self.arch=f"compute_{major.value}{minor.value}"
            self.check(self.driver.cuCtxCreate_v2(C.byref(self.ctx),0,dev))
            self._admit()
            ptx=self._compile()
            self.check(self.driver.cuModuleLoadData(C.byref(self.module),C.cast(ptx,P)))
            self.check(self.driver.cuModuleGetFunction(C.byref(self.fn),self.module,b"nv_mv"))
        except BaseException:
            self.close()
            raise

    def _bind(self):
        for name,args in {
            "cuInit":[C.c_uint], "cuDeviceGet":[C.POINTER(I),I],
            "cuDeviceGetAttribute":[C.POINTER(I),I,I],
            "cuCtxCreate_v2":[PP,C.c_uint,I],"cuCtxDestroy_v2":[P],
            "cuMemGetInfo_v2":[C.POINTER(Z),C.POINTER(Z)],
            "cuMemAlloc_v2":[C.POINTER(U),Z],"cuMemFree_v2":[U],
            "cuMemcpyHtoD_v2":[U,P,Z],"cuMemcpyDtoH_v2":[P,U,Z],
            "cuModuleLoadData":[PP,P],"cuModuleUnload":[P],
            "cuModuleGetFunction":[PP,P,C.c_char_p],
            "cuLaunchKernel":[P]+[C.c_uint]*7+[P,PP,PP],
            "cuCtxSynchronize":[]
        }.items():
            f=getattr(self.driver,name); f.argtypes=args; f.restype=I
        for name,args in {
            "nvrtcCreateProgram":[PP,C.c_char_p,C.c_char_p,I,C.POINTER(C.c_char_p),C.POINTER(C.c_char_p)],
            "nvrtcCompileProgram":[P,I,C.POINTER(C.c_char_p)],
            "nvrtcGetProgramLogSize":[P,C.POINTER(Z)],
            "nvrtcGetProgramLog":[P,P],
            "nvrtcGetPTXSize":[P,C.POINTER(Z)],"nvrtcGetPTX":[P,P],
            "nvrtcDestroyProgram":[PP]
        }.items():
            f=getattr(self.rtc,name); f.argtypes=args; f.restype=I

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA/NVRTC status {code}")

    def _compile(self, source=KERNEL):
        prog=P()
        self.check(self.rtc.nvrtcCreateProgram(C.byref(prog),source,b"neuravium_mv.cu",0,None,None))
        try:
            opts=(C.c_char_p*2)(("--gpu-architecture="+self.arch).encode(),b"--fmad=false")
            rc=self.rtc.nvrtcCompileProgram(prog,2,opts)
            if rc:
                n=Z();self.rtc.nvrtcGetProgramLogSize(prog,C.byref(n))
                log=C.create_string_buffer(n.value);self.rtc.nvrtcGetProgramLog(prog,log)
                raise RuntimeError(f"NVRTC status {rc}: {log.value.decode(errors='replace')}")
            n=Z();self.check(self.rtc.nvrtcGetPTXSize(prog,C.byref(n)))
            ptx=C.create_string_buffer(n.value)
            self.check(self.rtc.nvrtcGetPTX(prog,ptx))
            return ptx
        finally:
            self.rtc.nvrtcDestroyProgram(C.byref(prog))

    def _admit(self,n=0):
        free,total=Z(),Z()
        self.check(self.driver.cuMemGetInfo_v2(C.byref(free),C.byref(total)))
        if self.used+n>self.max:raise MemoryError(f"CUDA payload cap: used={self.used} requested={n} max={self.max}")
        if free.value-n<self.reserve:raise MemoryError(f"CUDA physical reserve: free={free.value} requested={n} reserve={self.reserve}")

    def driver_admission(self, margin_bytes=128*1024**2):
        if type(margin_bytes) is not int or margin_bytes<0:raise ValueError("invalid allocation margin")
        free,total=Z(),Z()
        self.check(self.driver.cuMemGetInfo_v2(C.byref(free),C.byref(total)))
        cap=max(0,min(self.max-self.used,free.value-self.reserve-margin_bytes))
        return dict(driver_free=free.value,driver_total=total.value,reserve=self.reserve,margin=margin_bytes,payload_cap=cap)

    def malloc(self,n):
        self._admit(n)
        ptr=U()
        self.check(self.driver.cuMemAlloc_v2(C.byref(ptr),n))
        self.alloc[ptr.value]=n
        self.used+=n
        self.peak=max(self.peak,self.used)
        return ptr.value

    def free(self,ptr):
        n=self.alloc[ptr]
        self.check(self.driver.cuMemFree_v2(ptr))
        del self.alloc[ptr]
        self.views.pop(ptr,None)
        self.used-=n

    def upload(self,w):
        w=np.ascontiguousarray(w)
        if w.dtype not in (np.dtype("float32"),np.dtype("float16"),np.dtype("uint8")):raise ValueError("unsupported CUDA upload dtype")
        ptr=self.malloc(w.nbytes)
        try:
            self.check(self.driver.cuMemcpyHtoD_v2(ptr,w.ctypes.data,w.nbytes))
            self.h2d+=w.nbytes
            return ptr
        except BaseException:
            self.free(ptr)
            raise

    def upload_into(self, ptr, w):
        w=np.ascontiguousarray(w)
        if w.dtype not in (np.dtype("float32"),np.dtype("float16"),np.dtype("uint8")) or ptr not in self.alloc or w.nbytes>self.alloc[ptr]:
            raise ValueError("staged CUDA payload capacity/dtype")
        self.check(self.driver.cuMemcpyHtoD_v2(ptr,w.ctypes.data,w.nbytes))
        self.h2d+=w.nbytes
        self.views[ptr]=w.nbytes

    def prepare_scratch(self, max_in, max_out):
        if self.scratch is not None:
            raise ValueError("scratch already prepared")
        x=self.malloc(max_in*4)
        try:
            y=self.malloc(max_out*4)
        except BaseException:
            self.free(x);raise
        self.scratch=(x,y)

    def matvec(self,ptr,shape,v):
        rows,n=shape
        v=np.ascontiguousarray(v,dtype=np.float32)
        if v.shape!=(n,) or self.views.get(ptr,self.alloc.get(ptr))!=rows*n*4:
            raise ValueError("CUDA shape mismatch")
        out=np.empty(rows,dtype=np.float32)
        if self.scratch is not None:
            x,y=self.scratch
            if v.nbytes>self.alloc[x] or out.nbytes>self.alloc[y]:
                raise ValueError("CUDA scratch bound")
            self.check(self.driver.cuMemcpyHtoD_v2(x,v.ctypes.data,v.nbytes))
            self.h2d+=v.nbytes
            return self._run(ptr,x,y,n,rows,out)
        x=self.upload(v)
        try:
            y=self.malloc(out.nbytes)
            try:return self._run(ptr,x,y,n,rows,out)
            finally:self.free(y)
        finally:self.free(x)

    def _run(self,ptr,x,y,n,rows,out):
        p,xp,yp,nn=U(ptr),U(x),U(y),I(n)
        args=(P*4)(*(C.cast(C.byref(a),P) for a in (p,xp,yp,nn)))
        self.check(self.driver.cuLaunchKernel(self.fn,rows,1,1,128,1,1,0,None,args,None))
        self.check(self.driver.cuCtxSynchronize())
        self.check(self.driver.cuMemcpyDtoH_v2(out.ctypes.data,y,out.nbytes))
        self.d2h+=out.nbytes
        self.calls+=1
        return out

    def close(self):
        if self.ctx:
            for ptr in list(self.alloc):
                self.free(ptr)
            if self.module:
                self.driver.cuModuleUnload(self.module)
                self.module=P()
            self.driver.cuCtxDestroy_v2(self.ctx)
            self.ctx=P()
        self.dll_dir.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()







