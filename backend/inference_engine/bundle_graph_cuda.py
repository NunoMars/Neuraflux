"""Grouped independent quantized projections in a single CUDA graph node.
Exactly the same row kernel, order of operations and encoded bytes as token graph.
Each block owns a single matrix and its output rows. No concatenation/copy.
"""
import ctypes as C
from .cuda import Cuda,KERNEL,P,U,I
from .native_half_cuda import QFAST
from .aligned_q4_cuda import WPACK
from .graph_cuda import GRAPH_SOURCE
from .token_graph_cuda import TokenGraphCuda,TokenGraphGGUF,TOK

SIGNATURE=b'extern "C" __global__ void nv_warp(const unsigned char*w,const float*x,float*y,int rows,int n,int kind) {'
NEW_SIGNATURE=b'''extern "C" __global__ void nv_bundle(
 const unsigned char*w0,float*y0,int rows0,int kind0,int blocks0,
 const unsigned char*w1,float*y1,int rows1,int kind1,int blocks1,
 const unsigned char*w2,float*y2,int rows2,int kind2,
 const float*x,int n) {
 int localBlock=blockIdx.x;
 const unsigned char*w;float*y;int rows,kind;
 if(localBlock<blocks0){w=w0;y=y0;rows=rows0;kind=kind0;}
 else if(localBlock<blocks0+blocks1){localBlock-=blocks0;w=w1;y=y1;rows=rows1;kind=kind1;}
 else{localBlock-=blocks0+blocks1;w=w2;y=y2;rows=rows2;kind=kind2;}
'''
ROW=b'int r=blockIdx.x*(blockDim.x/width)+threadIdx.x/width;'
if SIGNATURE not in WPACK or ROW not in WPACK:raise RuntimeError("warp kernel contract changed")
BUNDLE=WPACK.replace(SIGNATURE,NEW_SIGNATURE).replace(ROW,b'int r=localBlock*(blockDim.x/width)+threadIdx.x/width;')
KINDS={"q4_0":4,"q8_0":8,"q6_k":6,"f16":16}
class BundleGraphCuda(TokenGraphCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QFAST+WPACK+BUNDLE+GRAPH_SOURCE+TOK)
    def __init__(self,*args,**kwargs):
        self.bundle_nodes=0
        super().__init__(*args,**kwargs)
        try:
            self.bundle_fn=P()
            self.check(self.driver.cuModuleGetFunction(C.byref(self.bundle_fn),self.module,b"nv_bundle"))
        except BaseException:self.close();raise
    def bundle(self,items,x):
        if len(items) not in (2,3) or any(t[2] not in KINDS for t in items):return False
        if len({t[1][1] for t in items})!=1:raise ValueError("projection input mismatch")
        if len({t[3] for t in items})!=len(items):raise ValueError("aliased projection output")
        n=items[0][1][1];args=[];total=0
        for w,shape,kind,y in items:
            rows=shape[0];rpb=8 if kind=="q4_0" else 4
            blocks=(rows+rpb-1)//rpb
            args.extend((U(w),U(y),I(rows),I(KINDS[kind]),I(blocks)))
            total+=blocks
        if len(items)==2:args.extend((U(0),U(0),I(0),I(0),I(0)))
        self.launch(self.bundle_fn,total,*args[:14],U(x),I(n))
        self.bundle_nodes+=1
        return True

class BundleGraphGGUF(TokenGraphGGUF):
    def _same_input_mv(self,x,*pairs):
        items=[(self.weights[key],self.shapes[key],self.manifest["tensors"][key]["kind"],y) for key,y in pairs]
        if not self.gpu.bundle(items,x):super()._same_input_mv(x,*pairs)

