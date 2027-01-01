"""Explicit lab-only 7B memory profile; no changes to ordinary automatic admission."""
from dataclasses import asdict,replace
import hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
from .native_cpu_q8 import TARGET_SHA,CPU_RESERVE,PINS
MIB=1024**2
WEIGHT_MIB=5632
GRAPH_MIB=1024
TOTAL_MIB=6656
GPU_MIB=2560
HOST_PHYSICAL_MIN_MIB=11776 # weights+graph +4096 physical reserve +128 engine margin +896 wrapper buffer
CONTEXT=512
EXPERIMENT="NEURAFLUX_EXPERIMENTAL_LOW_RAM_Q8"
TIER_SHA="2c1b1578e3f0d5c173938fecea07d68f0d5f2d7da6df5a386ba66ab31b9635d9"
EXPECTED={"ram_weights":5153832960,"gpu_weights":2541289472,"disk_weights":0,"host_working_upper":353992704,"gpu_scratch":139449344,"batch_scratch_bytes":741376}
Q8_COUNT=144
Q8_WEIGHT_BYTES=5013504000

def tier_digest(tiers):
    return hashlib.sha256(json.dumps(tiers,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def check_actual(layout,tiers):
    if layout!=EXPECTED or tier_digest(tiers)!=TIER_SHA:
        raise ValueError("low-memory exact placement changed")

def verify_layout(path,context):
    """Header-only plan check; caller still verifies complete GGUF SHA before loading."""
    from .gguf import parse
    from .gguf_direct import describe_header
    from .quant import quant_plan,single_prefill_reservation
    from .standalone import placement_for
    if context!=CONTEXT or CPU_RESERVE!=GRAPH_MIB*MIB or TOTAL_MIB!=WEIGHT_MIB+GRAPH_MIB:
        raise ValueError("low-memory context or graph reservation changed")
    cfg,m=describe_header(parse(path),context)
    opts=dict(backend="hybrid",gpu_mib=GPU_MIB,stream_gpu=True,direct=False,prefetch=False,prefill_block=8,q8_batch=True)
    stage=max(r["bytes"] for k,r in m["tensors"].items() if len(r["shape"])==2 and k!="embed")
    batch=16*(max(cfg.width,cfg.ffn)+max(cfg.width,cfg.ffn,cfg.vocab))
    for ram in (7168,WEIGHT_MIB):
        plan=quant_plan(cfg,m,ram*MIB,GPU_MIB*MIB-batch,staging=stage,extra_work=single_prefill_reservation(cfg,8))
        layout=asdict(plan);tiers=layout.pop("tiers");layout["batch_scratch_bytes"]=batch
        if layout!=placement_for(SimpleNamespace(**opts,ram_mib=ram),cfg,m):raise ValueError("low-memory placement disagreement")
        check_actual(layout,tiers)
        q8=[k for k,tier in tiers.items() if tier=="ram" and k!="embed" and len(m["tensors"][k]["shape"])==2 and m["tensors"][k]["kind"]=="q8_0"]
        if len(q8)!=Q8_COUNT or sum(m["tensors"][k]["bytes"] for k in q8)!=Q8_WEIGHT_BYTES:
            raise ValueError("low-memory CPU matrix budget changed")
        if (Q8_COUNT*2*(2*MIB+256*1024)+4*MIB)>CPU_RESERVE:
            raise MemoryError("low-memory graph context budget")
    return {"placement":dict(EXPECTED),"tier_sha256":TIER_SHA,"q8_count":Q8_COUNT,"weight_bytes":Q8_WEIGHT_BYTES,"host_payload_mib":(EXPECTED["ram_weights"]+EXPECTED["host_working_upper"])/MIB}

def experimental_enabled():return os.environ.get(EXPERIMENT)=="1"

def select_experimental_pair(profile,path,digest,*,native):
    """Explicit predeclared lab control, not wired to the production auto selector."""
    from .auto_profile import available_ram,probe_gpu
    if (not experimental_enabled() or sys.platform!="win32" or digest.lower()!=TARGET_SHA or profile.backend!="hybrid"
        or profile.adapter is not None or profile.context!=CONTEXT or profile.gpu_mib!=GPU_MIB or profile.ram_mib<TOTAL_MIB
        or profile.prefill_block!=8 or not profile.nvrtc_pins):
        raise ValueError("low-memory explicit profile not admitted")
    free_g,name=probe_gpu()
    if available_ram()<HOST_PHYSICAL_MIN_MIB*MIB or free_g<3960 or name!="NVIDIA GeForce RTX 2050":
        raise MemoryError("low-memory physical admission")
    verify_layout(path,profile.context)
    folder=None
    if native:
        value=os.environ.get("NEURAFLUX_NATIVE_CPU_Q8_RUNTIME")
        if not value:raise ValueError("low-memory pinned CPU runtime missing")
        folder=Path(value).resolve(strict=True)
        for name,expected in PINS.items():
            dll=folder/name
            if dll.is_symlink() or not dll.is_file():raise ValueError("low-memory pinned CPU runtime missing")
            with dll.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=expected:raise ValueError("low-memory CPU runtime pin mismatch")
    return replace(profile,ram_mib=TOTAL_MIB if native else WEIGHT_MIB,fused_q8=True,adaptive_stream_lookup=False,
                   native_cpu_runtime=str(folder) if folder is not None else None,
                   note="Explicit lab experiment; identical pinned placement and unchanged operating reserves.")
