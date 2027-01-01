"""Research-only graph module sharing an existing WarpCuda context and allocator.
No second CUDA context and no independent physical budget. Separate graph state,
allocations and private token KV; borrowed owner is never destroyed."""
import ctypes as C
from .cuda import Cuda,P,U,I
from .bundle_graph_cuda import BundleGraphCuda,BundleGraphGGUF

class BorrowedGraphCuda(BundleGraphCuda):
    def __init__(self,owner,cap):
        self.owner=owner;self.cap=cap;self.owned=set()
        self.driver=owner.driver;self.rtc=owner.rtc;self.arch=owner.arch
        self.ctx=owner.ctx;self.alloc=owner.alloc;self.views=owner.views
        self.module=P();self.stream=P();self.graph=P();self.exec=P()
        self.fns={};self.bundle_nodes=0
        try:
            ptx=self._compile()
            self.check(self.driver.cuModuleLoadData(C.byref(self.module),C.cast(ptx,P)))
            for attr,name in (("fn","nv_mv"),("wfn","nv_warp"),("bundle_fn","nv_bundle")):
                fn=P();self.check(self.driver.cuModuleGetFunction(C.byref(fn),self.module,name.encode()));setattr(self,attr,fn)
            for name in ("rms","rope","storekv","attn","add","swiglu","embedrow","greedy"):
                fn=P();self.check(self.driver.cuModuleGetFunction(C.byref(fn),self.module,name.encode()));self.fns[name]=fn
            for name,args in {"cuStreamCreate":[C.POINTER(P),C.c_uint],"cuStreamDestroy_v2":[P],
                "cuStreamBeginCapture_v2":[P,I],"cuStreamEndCapture":[P,C.POINTER(P)],"cuStreamSynchronize":[P],
                "cuGraphInstantiateWithFlags":[C.POINTER(P),P,U],"cuGraphLaunch":[P,P],"cuGraphDestroy":[P],"cuGraphExecDestroy":[P]}.items():
                f=getattr(self.driver,name);f.argtypes=args;f.restype=I
            self.check(self.driver.cuStreamCreate(C.byref(self.stream),1))
        except BaseException:self.close();raise
    @property
    def h2d(self):return self.owner.h2d
    @h2d.setter
    def h2d(self,value):self.owner.h2d=value
    @property
    def d2h(self):return self.owner.d2h
    @d2h.setter
    def d2h(self,value):self.owner.d2h=value
    @property
    def calls(self):return self.owner.calls
    @calls.setter
    def calls(self,value):self.owner.calls=value
    def driver_admission(self,margin_bytes=128*2**20):
        data=self.owner.driver_admission(margin_bytes)
        data["payload_cap"]=min(data["payload_cap"],self.cap-sum(self.alloc[p] for p in self.owned))
        return data
    def malloc(self,n):
        available=self.driver_admission()["payload_cap"]
        if n>available:raise MemoryError(f"borrowed graph local cap: requested={n} available={available} owned={sum(self.alloc[p] for p in self.owned)}")
        p=self.owner.malloc(n);self.owned.add(p);return p
    def free(self,p):
        if p not in self.owned:raise ValueError("foreign allocation")
        self.owner.free(p);self.owned.remove(p)
    def close(self):
        if self.stream:
            self.check(self.driver.cuStreamSynchronize(self.stream));self.close_graph()
            self.check(self.driver.cuStreamDestroy_v2(self.stream));self.stream=P()
        for p in tuple(self.owned):self.free(p)
        if self.module:
            self.check(self.driver.cuModuleUnload(self.module));self.module=P()
        self.ctx=P()  # Never destroy the borrowed context.

class Prediction:
    def __init__(self,token):self.token=token
    def argmax(self):return self.token
    def copy(self):return self

class GraphTokenStepper:
    """Expose the native token-only graph to the experimental draft cache.
    Target still emits and verifies its own complete logits."""
    def __init__(self,graph):self.graph=graph;self.cfg=graph.cfg
    def reset(self):self.graph.reset()
    def rewind(self,pos):
        if type(pos) is not int or not 0<=pos<=self.graph.pos:raise ValueError("invalid graph rewind")
        self.graph.pos=pos
    def step(self,token):return Prediction(self.graph.step_token(token))
    def batch_step(self,tokens):return [self.step(t) for t in tokens]


"""Research-only native drafter, separate KV and scratch on one CUDA context."""
import time

class NativeDraft:
    """Target prompt is never fed to the draft as foreign token IDs. Its own
    verified chat template is used; only generated suffix pieces are bridged.
    Every proposal remains untrusted until target greedy verification."""
    def __init__(self, draft, gpu, draft_scratch, target_scratch, bridge, target_prompt, draft_prompt):
        self.draft=draft;self.gpu=gpu;self.draft_scratch=draft_scratch;self.target_scratch=target_scratch
        self.bridge=bridge;self.target_prompt=tuple(target_prompt);self.draft_prompt=tuple(draft_prompt)
        self.processed=[];self.last=None;self.calls=0;self.reused=0;self.wall_s=0.;self.abstained=0;self.proposed=0
        draft.reset()
    def __call__(self,history,cap):
        if not 0<=cap<=7 or tuple(history[:len(self.target_prompt)])!=self.target_prompt:
            raise ValueError("draft request identity")
        suffix=self.bridge.encode_target_prefix(history[len(self.target_prompt):])
        if suffix is None or not cap:
            self.abstained+=1;return [],0
        prefix=list(self.draft_prompt)+suffix
        if not prefix or len(prefix)+cap>self.draft.cfg.context:
            self.abstained+=1;return [],0
        start=time.perf_counter();self.calls+=1
        self.gpu.scratch=self.draft_scratch
        try:
            shared=0
            for a,b in zip(prefix,self.processed):
                if a!=b:break
                shared+=1
            if shared==len(prefix) and len(self.processed)==shared and self.last is not None:
                pass
            else:
                # A shorter prefix needs a fresh last logit, not a stale one.
                if shared==len(prefix):shared-=1
                self.draft.rewind(shared);self.processed=self.processed[:shared]
                self.reused+=shared
                for i in range(shared,len(prefix),4):
                    block=prefix[i:i+4]
                    self.last=self.draft.batch_step(block)[-1].copy();self.processed.extend(block)
            proposals=[]
            for _ in range(cap):
                token=int(self.last.argmax())
                mapped=self.bridge.map_draft_prefix([token],1)
                if not mapped:break
                proposals.extend(mapped)
                # Record only tokens actually evaluated in this separate KV.
                self.last=self.draft.step(token).copy();self.processed.append(token)
            self.proposed+=len(proposals)
            return proposals,2 if proposals else 0
        finally:
            self.gpu.scratch=self.target_scratch
            self.wall_s+=time.perf_counter()-start


TARGET_SHA="f326f5f4f137f3ad30f8c9cc21d4d39e54476583e8306ee2931d5a022cb85b06"
DRAFT_SHA="da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556"
DRAFT_GPU_MIB=640
DRAFT_HOST_MIB=512
DRAFT_CONTEXT=128
