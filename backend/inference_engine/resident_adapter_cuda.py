"""Research-only GPU resident LoRA/magnitude overlay without base merge or host copies."""
import ctypes as C
from .cuda import Cuda,KERNEL,P,U,I
from .native_half_cuda import QFAST
from .bundle_graph_cuda import BundleGraphCuda,BundleGraphGGUF,WPACK,BUNDLE
from .graph_cuda import GRAPH_SOURCE
from .token_graph_cuda import TOK
from .resident_cuda import F
from .gguf_direct import describe
from .adapter_gguf import load_adapter

ADAPTER_SOURCE=b"""
extern "C" __global__ void adapter_ax(const float*a,const float*x,float*h,int rank,int n){
    int i=blockIdx.x;
    __shared__ float part[128];int t=threadIdx.x;
    float s=0;for(int j=t;j<n;j+=128)s+=a[(long long)i*n+j]*x[j];
    part[t]=s;__syncthreads();
    for(int k=64;k;k/=2){if(t<k)part[t]+=part[t+k];__syncthreads();}
    if(t==0&&i<rank)h[i]=part[0];
}
extern "C" __global__ void adapter_by(const float*b,const float*h,float*y,const float*g,int rows,int rank,float scale){
    int i=blockIdx.x*128+threadIdx.x;if(i>=rows)return;
    float v=0;for(int j=0;j<rank;j++)v+=b[(long long)i*rank+j]*h[j];
    float q=y[i]+scale*v;y[i]=g?q*g[i]:q;
}
"""
class ResidentAdapterCuda(BundleGraphCuda):
    def _compile(self):return Cuda._compile(self,KERNEL+QFAST+WPACK+BUNDLE+GRAPH_SOURCE+TOK+ADAPTER_SOURCE)
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        try:
            for name in ("adapter_ax","adapter_by"):
                fn=P();self.check(self.driver.cuModuleGetFunction(C.byref(fn),self.module,name.encode()));self.fns[name]=fn
        except BaseException:self.close();raise

class ResidentAdapterGGUF(BundleGraphGGUF):
    def __init__(self,path,*,adapter_dir,adapter_sha,adapter_ram_budget,adapter_gpu_budget,expected_sha,context,gpu,ram_budget):
        if type(adapter_ram_budget) is not int or not 1<=adapter_ram_budget<ram_budget:raise MemoryError("adapter host cap")
        if type(adapter_gpu_budget) is not int or adapter_gpu_budget<=0:raise MemoryError("adapter GPU cap")
        cfg,_=describe(path,expected_sha,context)
        tensors,payload=load_adapter(adapter_dir,adapter_sha,expected_sha,cfg,adapter_ram_budget)
        rank=max(e[0].shape[0] for e in tensors.values())
        need=payload+4*rank
        if need>adapter_gpu_budget:raise MemoryError("adapter GPU cap")
        self.device_ad={};self.adapter_bytes=payload;self.adapter_scratch=4*rank
        super().__init__(path,expected_sha=expected_sha,context=context,gpu=gpu,ram_budget=ram_budget-adapter_ram_budget)
        try:
            if need>gpu.driver_admission()["payload_cap"]:raise MemoryError("adapter GPU admission")
            gpu.close_graph()
            def upload(v):
                p=Cuda.upload(gpu,v);self.alloc.append(p);return p
            self.ax=gpu.malloc(self.adapter_scratch);self.alloc.append(self.ax)
            base_payload=gpu.used-self.adapter_scratch
            for key,entry in tensors.items():
                a,b,scale=entry[:3];ap,bp=upload(a),upload(b);gp=upload(entry[3]) if len(entry)==4 else 0
                self.device_ad[key]=(ap,bp,gp,a.shape[0],float(scale))
            if gpu.used-base_payload!=need:raise RuntimeError("actual adapter allocation")
            gpu.capture(self._forward)
        except BaseException:self.close();raise
    def _overlay(self,key,x,y):
        if key not in self.device_ad:return
        a,b,g,rank,scale=self.device_ad[key];rows,n=self.shapes[key];gpu=self.gpu
        gpu.op("adapter_ax",rank,U(a),U(x),U(self.ax),I(rank),I(n))
        gpu.op("adapter_by",(rows+127)//128,U(b),U(self.ax),U(y),U(g),I(rows),I(rank),F(scale))
    def _mv(self,key,x,y):
        super()._mv(key,x,y);self._overlay(key,x,y)
    def _same_input_mv(self,x,*pairs):
        # Use the grouped base projection, then overlay each independently.
        # Fallback base path must not apply the overlay twice.
        items=[(self.weights[k],self.shapes[k],self.manifest["tensors"][k]["kind"],y) for k,y in pairs]
        if self.gpu.bundle(items,x):
            for k,y in pairs:self._overlay(k,x,y)
        else:
            for k,y in pairs:self._mv(k,x,y)
