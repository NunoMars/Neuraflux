"""Research-only elastic staging planner for dense GGUF streaming.

Enumerates finite distinct tensor extents using the existing conservative memory
accounting. A stage may be smaller than a large tensor ONLY if that tensor is
proved GPU resident. Direct buffers only cover disk extents (embedding row).
No allocation, download, model execution or production activation occurs here.
"""
from dataclasses import dataclass
from .packed import ALIGN,align
from .quant import quant_plan,single_prefill_reservation

@dataclass(frozen=True)
class ElasticPlan:
    stage_bytes:int
    direct_bytes:int
    slot_bytes:int
    placement:object
    logical_disk_per_token:int
    logical_h2d_per_token:int


def choose_elastic_plan(cfg,manifest,ram_budget,gpu_budget,*,rows=8,slots=1):
    if slots not in (1,2):raise ValueError("staging slot count")
    t=manifest["tensors"]
    if not t or set(t)!=set(cfg.shapes()) or not 1<=len(t)<=8192:raise ValueError("tensor geometry")
    sizes={k:r["bytes"] for k,r in t.items()}
    if any(type(n) is not int or n<=0 for n in sizes.values()):raise ValueError("tensor extent")
    embed=t["embed"]
    if len(embed["shape"])!=2 or embed["shape"][0]<=0 or embed["bytes"]%embed["shape"][0]:raise ValueError("embedding row extent")
    embed_row=embed["bytes"]//embed["shape"][0]
    matrices={k:n for k,n in sizes.items() if k!="embed" and len(t[k]["shape"])==2}
    if not matrices:raise ValueError("no matrix")
    stages=[0,*sorted(set(matrices.values()))]
    if len(stages)>512:raise ValueError("unbounded staging search")
    base_direct=max(embed_row,max((n for k,n in sizes.items() if len(t[k]["shape"])==1),default=0))
    found=[]
    for stage in stages:
        direct=max(stage,base_direct);host_io=2*align(direct+ALIGN)
        # Put matrices requiring direct GPU residence first; leave the row-only
        # embedding to the end. Any greedy placement still gets verified below.
        keys=sorted(t,key=lambda k:(0 if k in matrices and matrices[k]>stage else 2 if k=="embed" else 1))
        ordered={**manifest,"tensors":{k:t[k] for k in keys}}
        try:p=quant_plan(cfg,ordered,ram_budget,gpu_budget,staging=slots*stage,extra_work=host_io+single_prefill_reservation(cfg,rows))
        except (MemoryError,ValueError):continue
        tier=p.tiers
        if any(n>stage and tier[k]!="gpu" for k,n in matrices.items()):continue
        if any((embed_row if k=="embed" else n)>direct for k,n in sizes.items() if tier[k]=="disk"):continue
        if p.ram_weights+p.host_working_upper>ram_budget or p.gpu_weights+p.gpu_scratch>gpu_budget:continue
        disk=sum(embed_row if k=="embed" else n for k,n in sizes.items() if tier[k]=="disk")
        h2d=sum(n for k,n in matrices.items() if tier[k]!="gpu")
        found.append(ElasticPlan(stage,direct,slots*stage,p,disk,h2d))
    if not found:raise MemoryError("no bounded elastic streaming plan")
    return min(found,key=lambda p:(p.logical_disk_per_token,p.logical_h2d_per_token,p.slot_bytes,p.direct_bytes))
