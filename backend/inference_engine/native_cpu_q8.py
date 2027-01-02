"""Native Q8 CPU matrix execution via a pinned local GGML ABI (MIT). No runtime downloads."""
import ctypes as C,os,hashlib,threading
from pathlib import Path
import numpy as np
TARGET_SHA="f326f5f4f137f3ad30f8c9cc21d4d39e54476583e8306ee2931d5a022cb85b06"
CPU_RESERVE=1024*1024**2
GRAPH_CAP=224
WORK_CAP=4*1024**2
P=C.c_void_p
PINS={"ggml-base.dll":"71ece3f497486a5cd3c08893039b0ae44a8eae3833c157b7ef55e475ba3892c1","ggml-cpu-haswell.dll":"f172cffa8600ade4d46d8c0ea403c5f3159b48d589202cfb058a6befd2355c77","libomp.dll":"1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40"}
class Init(C.Structure):
    _fields_=[("mem_size",C.c_size_t),("mem_buffer",P),("no_alloc",C.c_bool)]
class CPlan(C.Structure):
    # Pinned ggml-cpu.h from commit 7b923e60af99239b876f33c192b736623ab573cf.
    _fields_=[("work_size",C.c_size_t),("work_data",P),("n_threads",C.c_int),
              ("threadpool",P),("abort_callback",P),("abort_callback_data",P),("use_ref",C.c_bool)]

def reconstruct_q8_activation(x):
    """Lab: reconstruct the input quantization to correct its residual."""
    x=np.asarray(x,np.float32)
    if x.ndim not in (1,2) or x.shape[-1]%32 or not np.all(np.isfinite(x)):
        raise ValueError("invalid Q8 residual input")
    blocks=x.reshape(-1,32)
    scale=np.max(np.abs(blocks),axis=1)/np.float32(127)
    quant=np.rint(blocks/np.where(scale==0,1,scale)[:,None]).clip(-127,127).astype(np.int8)
    return (quant.astype(np.float32)*scale.astype(np.float16).astype(np.float32)[:,None]).reshape(x.shape)

def corrected_native(graph,x):
    x=np.ascontiguousarray(x,dtype=np.float32)
    residual=x-reconstruct_q8_activation(x)
    return graph.compute(x)+graph.compute(residual)


class GGMLBorrowedMatvec:
    """Use a read-only existing weight array, never duplicate the matrix."""
    def __init__(self,a,shape,x,library):
        self.ctx=self.wctx=self.buffer=None;self.a=a;self.input_rows=int(x.shape[0]) if x.ndim==2 else 1
        if not a.flags.c_contiguous or a.dtype!=np.uint8:raise ValueError("borrowed matrix must be contiguous Q8")
        self.b,self.c=library.libs;self.library=library
        for n,t,r in (("ggml_init",[Init],P),("ggml_free",[P],None),("ggml_new_tensor_2d",[P,C.c_int,C.c_int64,C.c_int64],P),("ggml_get_data",[P],P),("ggml_nbytes",[P],C.c_size_t),("ggml_mul_mat",[P,P,P],P),("ggml_new_graph",[P],P),("ggml_build_forward_expand",[P,P],None),("ggml_backend_cpu_buffer_type",[],P),("ggml_backend_buft_get_alignment",[P],C.c_size_t),("ggml_backend_cpu_buffer_from_ptr",[P,C.c_size_t],P),("ggml_backend_tensor_alloc",[P,P,P],C.c_int),("ggml_backend_buffer_free",[P],None),("ggml_used_mem",[P],C.c_size_t)):
            f=getattr(self.b,n);f.argtypes=t;f.restype=r
        self.c.ggml_cpu_init.argtypes=[];self.c.ggml_cpu_init.restype=None
        self.c.ggml_graph_plan.argtypes=[P,C.c_int,P];self.c.ggml_graph_plan.restype=CPlan;self.c.ggml_graph_compute.argtypes=[P,C.POINTER(CPlan)];self.c.ggml_graph_compute.restype=C.c_int
        try:
            align=self.b.ggml_backend_buft_get_alignment(self.b.ggml_backend_cpu_buffer_type())
            if not align or a.ctypes.data%align:raise ValueError("borrowed matrix alignment")
            self.wctx=self.b.ggml_init(Init(256*1024,None,True));self.ctx=self.b.ggml_init(Init(2*1024**2,None,False))
            if not self.wctx or not self.ctx:raise MemoryError("ggml contexts")
            w=self.b.ggml_new_tensor_2d(self.wctx,8,shape[1],shape[0]);v=self.b.ggml_new_tensor_2d(self.ctx,0,shape[1],self.input_rows)
            if not w or not v or self.b.ggml_nbytes(w)!=a.nbytes or self.b.ggml_nbytes(v)!=x.nbytes:raise RuntimeError("ggml tensor shape")
            self.buffer=self.b.ggml_backend_cpu_buffer_from_ptr(a.ctypes.data,a.nbytes)
            if not self.buffer or self.b.ggml_backend_tensor_alloc(self.buffer,w,a.ctypes.data)!=0 or self.b.ggml_get_data(w)!=a.ctypes.data:raise RuntimeError("borrowed pointer identity")
            self.v=v;self.input_size=x.nbytes;C.memmove(self.b.ggml_get_data(v),x.ctypes.data,x.nbytes);self.y=self.b.ggml_mul_mat(self.ctx,w,v);self.g=self.b.ggml_new_graph(self.ctx);self.b.ggml_build_forward_expand(self.g,self.y);self.rows=shape[0]
            self.alignment=align
            if self.b.ggml_nbytes(self.y)!=self.rows*self.input_rows*4:raise RuntimeError("ggml output size")
            self.plan=self.c.ggml_graph_plan(self.g,6,None)
            if self.plan.work_size>WORK_CAP:raise MemoryError("CPU graph workspace cap")
            self.plan.work_data=library.work_ptr
        except BaseException:self.close();raise
    def compute(self,x):
        self.library.check_owner()
        x=np.ascontiguousarray(x,dtype=np.float32)
        n=1 if x.ndim==1 else x.shape[0]
        if x.ndim not in (1,2) or not 1<=n<=self.input_rows or x.nbytes*self.input_rows!=self.input_size*n:raise ValueError("input shape")
        if n<self.input_rows:
            padded=np.zeros((self.input_rows,x.shape[-1]),np.float32);padded[:n]=x;x=padded
        if not self.ctx:raise RuntimeError("closed CPU graph")
        C.memmove(self.b.ggml_get_data(self.v),x.ctypes.data,x.nbytes)
        if self.c.ggml_graph_compute(self.g,C.byref(self.plan))!=0:raise RuntimeError("native CPU compute")
        out=np.ctypeslib.as_array((C.c_float*(self.rows*self.input_rows)).from_address(self.b.ggml_get_data(self.y))).copy().reshape(self.input_rows,self.rows)[:n]
        return out[0] if self.input_rows==1 else out
    def close(self):
        if self.ctx:self.b.ggml_free(self.ctx);self.ctx=None
        if self.buffer:self.b.ggml_backend_buffer_free(self.buffer);self.buffer=None
        if self.wctx:self.b.ggml_free(self.wctx);self.wctx=None
        self.a=None


class CPULibrary:
    def __init__(self, path):
        from numpy._core._multiarray_umath import __cpu_features__
        if os.name!="nt" or C.sizeof(P)!=8 or not all(__cpu_features__.get(x,False) for x in ("AVX2","FMA3","F16C")):
            raise ValueError("native Q8 requires Windows x64 AVX2/FMA/F16C")
        folder=Path(path).resolve(strict=True)
        if not folder.is_dir():raise ValueError("native Q8 runtime directory")
        self.owner=threading.get_ident();self.folder=None
        self.work=np.empty(WORK_CAP+64,np.uint8)
        self.work_ptr=(self.work.ctypes.data+63)&~63
        try:
            for n,digest in PINS.items():
                dll=folder/n
                if dll.is_symlink() or not dll.is_file():raise ValueError("missing pinned CPU library")
                with dll.open("rb") as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=digest:raise ValueError("unverified CPU library")
            self.folder=os.add_dll_directory(str(folder))
            self.omp=C.CDLL(str(folder/"libomp.dll"))
            b=C.CDLL(str(folder/"ggml-base.dll"));c=C.CDLL(str(folder/"ggml-cpu-haswell.dll"));c.ggml_cpu_init.argtypes=[];c.ggml_cpu_init.restype=None;c.ggml_cpu_init();self.libs=(b,c)
        except BaseException:self.close();raise
    def check_owner(self):
        if threading.get_ident()!=self.owner or self.folder is None:raise RuntimeError("native CPU workspace requires its owning thread")
    def close(self):
        if self.folder:self.folder.close();self.folder=None


from .q8_batch_gguf import Q8BatchGGUF

class NativeCPUQ8GGUF(Q8BatchGGUF):
    """Serial owner-thread hybrid: RAM Q8 on CPU, GPU and file tiers unchanged."""
    def __init__(self,*args,native_cpu_runtime,native_graph_cap=GRAPH_CAP,**kwargs):
        if type(native_graph_cap) is not int or not 1<=native_graph_cap<=GRAPH_CAP:raise ValueError("native CPU graph cap")
        self.cpu_graphs={};self.cpu_batch_graphs={};self.cpu_lib=None
        self.cpu_matrix_calls=0;self.cpu_batch_row_ops=0
        # The raw Q8 activation path failed the matched-token gate.
        # Always apply the qualified residual correction to the pinned route.
        self.correct_q8_residual=True
        super().__init__(*args,**kwargs)
        try:
            self.cpu_lib=CPULibrary(native_cpu_runtime)
            for key,a in self.ram.items():
                spec=self.manifest["tensors"][key];shape=tuple(spec["shape"])
                if key=="embed" or len(shape)!=2 or spec["kind"]!="q8_0" or a.ctypes.data%32 or not a.flags.c_contiguous:continue
                if len(self.cpu_graphs)>=native_graph_cap:raise MemoryError("native CPU graph reserve exceeded")
                self.cpu_graphs[key]=GGMLBorrowedMatvec(a,shape,np.zeros(shape[1],np.float32),self.cpu_lib)
                self.cpu_batch_graphs[key]=GGMLBorrowedMatvec(a,shape,np.zeros((8,shape[1]),np.float32),self.cpu_lib)
            if not self.cpu_graphs:raise RuntimeError("no aligned native CPU Q8 matrices admitted")
        except BaseException:self.close();raise
    def mv(self,key,v):
        if key in self.cpu_graphs:
            self.cpu_matrix_calls+=1
            graph=self.cpu_graphs[key]
            return corrected_native(graph,v) if self.correct_q8_residual else graph.compute(v)
        return super().mv(key,v)
    def batch_mv(self,key,rows):
        if key in self.cpu_batch_graphs:
            self.cpu_batch_row_ops+=len(rows)
            graph=self.cpu_batch_graphs[key]
            return corrected_native(graph,rows) if self.correct_q8_residual else graph.compute(rows)
        return super().batch_mv(key,rows)
    def close(self):
        for graph in self.cpu_batch_graphs.values():graph.close()
        self.cpu_batch_graphs.clear()
        for graph in self.cpu_graphs.values():graph.close()
        self.cpu_graphs.clear()
        if self.cpu_lib:self.cpu_lib.close();self.cpu_lib=None
        super().close()
