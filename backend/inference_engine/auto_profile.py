"""Conservative, inspectable automatic hardware admission for the native studio.

Every selection still passes the engine's hash, architecture, placement and
live memory guards. CUDA is optional and only admitted with an existing SDK.
"""
from dataclasses import dataclass,replace
import hashlib,re
import os
from pathlib import Path
import subprocess
import sys

from .gguf import parse, config_from_header
from .standalone import MIB, MAX_CONTEXT, HOST_MARGIN, available_ram


@dataclass(frozen=True)
class AutoProfile:
    context: int
    ram_mib: int
    gpu_mib: int
    nvrtc: str
    backend: str
    deadline_s: int
    note: str
    nvrtc_pins: tuple|None=None
    adapter: tuple|None=None
    prefill_block: int=4
    adaptive_stream_lookup: bool=False
    fused_q8: bool=False
    native_cpu_runtime: str|None=None
    dual_nvme: tuple|None=None
    yi34b_config: str|None=None
    compact13_config: str|None=None


def installed_nvrtc():
    if sys.platform != "win32":return ""
    # Only SDK locations explicitly configured or installed under Program Files,
    # plus a product/runtime-specific explicit override (no download).
    override=os.environ.get("NEURAFLUX_NVRTC","")
    if override:
        dll=Path(override)
        pin=os.environ.get("NEURAFLUX_NVRTC_SHA256","").lower()
        builtins_pin=os.environ.get("NEURAFLUX_NVRTC_BUILTINS_SHA256","").lower()
        if dll.is_absolute() and dll.is_file() and dll.name.lower().startswith("nvrtc64_") and dll.suffix.lower()==".dll" and "builtins" not in dll.name.lower() and re.fullmatch(r"[0-9a-f]{64}",pin) and re.fullmatch(r"[0-9a-f]{64}",builtins_pin):
            companions=list(dll.parent.glob("nvrtc-builtins64_*.dll"))
            if len(companions)==1 and companions[0].is_file():
                try:
                    with dll.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
                    with companions[0].open("rb") as f:actual_builtins=hashlib.file_digest(f,"sha256").hexdigest()
                    if actual==pin and actual_builtins==builtins_pin:return str(dll.resolve())
                except OSError:pass
        # An explicit but untrusted/mismatched path is never executed.
        return ""
    candidates=[]
    for key in ("CUDA_PATH", *sorted(k for k in os.environ if k.startswith("CUDA_PATH_V"))):
        if os.environ.get(key):candidates.append(Path(os.environ[key]))
    base=Path(os.environ.get("ProgramFiles",r"C:\Program Files"))/"NVIDIA GPU Computing Toolkit"/"CUDA"
    if base.is_dir():candidates.extend(sorted(base.glob("v*"),reverse=True))
    # A user-installed NVIDIA Python NVRTC wheel may place the DLL in the
    # dedicated product environment; it is not a mandatory dependency.
    for folder in (Path(sys.prefix)/"Lib/site-packages/nvidia/cuda_nvrtc/bin",Path(sys.prefix)/"Lib/site-packages/nvidia/cuda_nvrtc/bin/x64"):
        if folder.is_dir():
            for dll in sorted(folder.glob("nvrtc64_*.dll"),reverse=True):
                if dll.is_file() and "builtins" not in dll.name.lower():return str(dll.resolve())
    for sdk in candidates:
        if not sdk.is_absolute():continue
        for folder in (sdk/"bin"/"x64",sdk/"bin"):
            if not folder.is_dir():continue
            for dll in sorted(folder.glob("nvrtc64_*.dll"),reverse=True):
                if dll.is_file() and "builtins" not in dll.name.lower():return str(dll.resolve())
    return ""


def probe_gpu():
    """Driver device zero only; never assume GPU capacity when NVML is absent."""
    if sys.platform != "win32":return (0,"Linux CPU execution; CUDA backend is Windows-only.")
    exe=Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32"/"nvidia-smi.exe"
    if not exe.is_file():return (0,"NVIDIA telemetry not available; CPU selected.")
    try:
        output=subprocess.run([str(exe),"--query-gpu=index,name,memory.free","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).stdout
        from csv import reader
        for row in reader(output.splitlines()):
            if len(row)==3 and row[0].strip()=="0":
                free=int(row[2].strip());return (free,row[1].strip()) if free>0 else (0,"GPU memory not available; CPU selected.")
    except (OSError,ValueError,subprocess.SubprocessError):pass
    return (0,"NVIDIA free VRAM not observable; CPU selected.")


def auto_profile(path, *, available_bytes=None, gpu_info=None, nvrtc_path=None):
    model=Path(path).resolve(strict=True)
    if not model.is_file() or model.suffix.lower()!=".gguf":raise ValueError("Select a local .gguf file.")
    header=parse(model)
    metadata=header["metadata"]
    if metadata.get("general.architecture")!="llama":raise ValueError("Unsupported model architecture: this build admits dense Llama-style GGUF only.")
    limit=metadata.get("llama.context_length")
    if type(limit) is not int or limit<2:raise ValueError("Unsupported GGUF context geometry.")
    # Avoid an oversized KV cache by default; advanced settings may raise context.
    context=min(256 if model.stat().st_size>8*1024**3 else 512,MAX_CONTEXT,limit)
    config_from_header(header,context)
    physical=(available_ram() if available_bytes is None else available_bytes)//MIB
    margin=max(512,physical//20)
    ram=physical-4096-HOST_MARGIN//MIB-margin
    if ram<1:raise MemoryError("Not enough physical RAM for the engine's 4096 MiB reserve; close applications and retry.")
    ram=min(ram,1024*1024)
    gpu_free,name=probe_gpu() if gpu_info is None else gpu_info
    nvrtc=installed_nvrtc() if nvrtc_path is None else nvrtc_path
    # WDDM/context/kernel setup consumes VRAM not reported as payload. A
    # For <=4 GiB cards keep at least 1 GiB outside our planned payload,
    # round down to a 256 MiB budget and cap at the tested 2560 MiB.
    # Live CUDA admission independently checks physical headroom.
    gpu_cap=min(2560,(max(0,gpu_free-1024)//256)*256) if gpu_free<=4096 else min(int(gpu_free*.8),max(0,gpu_free-1536))
    gpu=max(0,min(1024*1024,gpu_cap)) if nvrtc and gpu_free>=1024 else 0
    pins=None
    if gpu:
        from .nvrtc_pins import calculate_pins
        try:
            if os.environ.get("NEURAFLUX_NVRTC") and nvrtc_path is None:
                pins=(os.environ.get("NEURAFLUX_NVRTC_SHA256","").lower(),os.environ.get("NEURAFLUX_NVRTC_BUILTINS_SHA256","").lower())
                if calculate_pins(nvrtc)!=pins:raise ValueError("explicit NVRTC pin changed")
            else:pins=calculate_pins(nvrtc)
        except (OSError,ValueError):gpu=0;nvrtc=""
    if gpu:
        note=f"Automatic hybrid: {name}, {gpu} MiB GPU budget; {ram} MiB RAM budget; model hash and live admission still required."
    elif gpu_free and not nvrtc:
        note=f"Detected {name}, but no installed compatible NVRTC SDK found. Automatic CPU/RAM/file-backed mode selected; advanced CUDA setup optional."
    else:
        note=f"Automatic CPU/RAM/file-backed mode. {name}"
    block=automatic_prefill_block(header,context,ram,gpu,model.stat().st_size,bool(pins))
    if block==8:note+=" Eight-position prefill selected; static placement remains within both budgets."
    # Candidate-only experiment: streaming weights, admitted eight-row path, no new allocation.
    adaptive=(block==8 and gpu>0 and model.stat().st_size>gpu*MIB)
    if adaptive:note+=" Experimental verified history drafting; disables on first complete miss."
    return AutoProfile(context,ram,gpu,nvrtc if gpu else "","hybrid",600 if model.stat().st_size>(ram+gpu)*MIB else 120,note,pins if gpu else None,prefill_block=block,adaptive_stream_lookup=adaptive)


def automatic_prefill_block(header,context,ram_mib,gpu_mib,model_bytes,pinned):
    """Only widen prefill for admitted GPU Q4/Q8 models without displacing weights.

    This is planning from unverified metadata, not permission to load the file.
    The engine still independently verifies SHA, placement and live reserves.
    """
    if gpu_mib<1792 or ram_mib<3072 or context<8:return 4
    from types import SimpleNamespace
    from .gguf_direct import describe_header
    from .standalone import placement_for
    try:
        cfg,manifest=describe_header(header,context)
        matrix_kinds={t["kind"] for t in manifest["tensors"].values() if len(t["shape"])==2}
        if not matrix_kinds or not matrix_kinds<={"q4_0","q8_0"}:return 4
        stream=model_bytes>gpu_mib*MIB
        direct=stream and sys.platform=="win32" and model_bytes>(ram_mib+gpu_mib)*MIB
        prefer=direct and pinned and model_bytes>=16*1024**3
        options=dict(backend="hybrid",ram_mib=ram_mib,gpu_mib=gpu_mib,stream_gpu=stream,direct=direct,prefetch=direct,prefer_pinned_io=prefer)
        a=placement_for(SimpleNamespace(**options,prefill_block=4),cfg,manifest)
        b=placement_for(SimpleNamespace(**options,prefill_block=8),cfg,manifest)
        if b["disk_weights"]>a["disk_weights"] or b["gpu_weights"]<a["gpu_weights"]:return 4
        return 8
    except (MemoryError,ValueError,KeyError,OverflowError):
        return 4

# Exact 4-row continuation receipts for these two immutable local artifacts.
_RETAIN_FOUR = {
    "da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556": 2048,
    "604ed72026eb835e2c7d5ceb22fb5c0c7a2f14b33a5e3235717507847265a4dd": 3072,
}

def automatic_retained_prefix(profile, digest, *, manual=False):
    """Retain verified generated blocks without increasing the KV allocation."""
    if profile.adapter is not None:return bool(not manual and (profile.yi34b_config is not None or profile.compact13_config is not None) and profile.adapter[2]==64)
    if profile.backend=="bundle-graph":return bool(not manual and digest.lower() in _RESIDENT_SHA and profile.nvrtc_pins)
    if profile.backend!="hybrid":return False
    if getattr(profile,"yi34b_config",None) is not None:return not manual
    if profile.prefill_block == 8:return True
    if manual or profile.prefill_block != 4 or sys.platform != "win32":return False
    minimum = _RETAIN_FOUR.get(digest.lower())
    return bool(minimum is not None and profile.ram_mib >= minimum and
                profile.gpu_mib >= 1792 and profile.nvrtc_pins)

# Prospective speed and exact warm-cache receipts on RTX 2050, immutable weights.
_RESIDENT_SHA = frozenset((
    "da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556",
    "9a496b3352a7153be348279eb9205901524b71659e1b8700217d61b24af16b68",
))

def select_verified_resident(profile, path, digest):
    """Called only after hashing, for automatic non-adapter Studio selections."""
    if (sys.platform!="win32" or digest.lower() not in _RESIDENT_SHA or
        profile.backend!="hybrid" or profile.adapter is not None or
        profile.context!=512 or profile.ram_mib<3072 or profile.gpu_mib!=2560 or not profile.nvrtc_pins):return profile
    free,name=probe_gpu()
    if free<3960 or name!="NVIDIA GeForce RTX 2050" or available_ram()<8192*MIB:return profile
    from types import SimpleNamespace
    from .gguf_direct import describe_header
    from .standalone import placement_for
    try:
        cfg,manifest=describe_header(parse(path),profile.context)
        placement_for(SimpleNamespace(backend="bundle-graph",ram_mib=profile.ram_mib,gpu_mib=profile.gpu_mib),cfg,manifest)
    except (MemoryError,ValueError,KeyError,OverflowError,OSError):return profile
    return replace(profile,backend="bundle-graph",prefill_block=4,adaptive_stream_lookup=False,
                   note="Verified resident GPU route: full-logit native graph with same-session position cache; live memory guards still apply.")

def retry_auto_profile(profile, error, attempts, *, manual=False):
    """Bounded automatic recovery: lower admitted GPU payload before CPU fallback.
    No reduction of reserves, no retries after readiness, no manual override."""
    if manual or profile is None or profile.gpu_mib<=0 or type(attempts) is not int or not 0<=attempts<2:
        return None
    if getattr(profile,"yi34b_config",None) is not None or getattr(profile,"compact13_config",None) is not None:return None
    if profile.dual_nvme is not None:
        detail=str(error).lower()
        if not any(word in detail for word in ("13b physical admission","host budget plus physical reserve not available","physical host reserve violated")):
            return None
        from .dual_route_13b import PROFILES
        try:
            free=available_ram()//MIB
            lower=[t for t,p in PROFILES.items() if t<profile.ram_mib and free>=p['physical']]
        except (RuntimeError,OSError,MemoryError,ValueError):
            return None
        if not lower:return None
        total=max(lower)
        return replace(profile,ram_mib=total,note=f"13B host admission changed; retrying the lower verified {total} MiB profile with unchanged reserves.")
    if profile.native_cpu_runtime is not None and attempts==0:
        from .native_cpu_low_memory import WEIGHT_MIB
        return replace(profile,ram_mib=WEIGHT_MIB,native_cpu_runtime=None,adaptive_stream_lookup=False,
                       note="Native CPU startup refused; retrying the original GPU hybrid with unchanged reserves.")
    detail=str(error).lower()
    if not any(word in detail for word in ("cuda","nvrtc","gpu","resident full payload")):
        return None
    memory=any(word in detail for word in ("cuda budget plus physical reserve","cuda physical reserve","cuda payload cap","resident full payload exceeds admission"))
    # One lower GPU retry for an explicit admission refusal. GPU memory budgets
    # are only maxima; the new child independently rechecks real physical limits.
    lower=max(0,((profile.gpu_mib*9//10)//256)*256)
    if attempts==0 and memory and lower>=1024 and profile.nvrtc_pins and profile.adapter is None:
        return replace(profile,backend="hybrid",gpu_mib=lower,prefill_block=4,adaptive_stream_lookup=False,fused_q8=False,
                       note=f"GPU admission refused the previous budget; retrying with {lower} MiB on the GPU. Physical reserves are unchanged.")
    # Invalid SDK, adapter-specific setup failure or unsuccessful lower GPU retry.
    return replace(profile,backend="hybrid",gpu_mib=0,nvrtc="",nvrtc_pins=None,prefill_block=4,adaptive_stream_lookup=False,fused_q8=False,
                   note="Automatic CUDA startup failed; retrying with CPU/RAM/file-backed mode.")

_FUSED_Q8_SHA="f326f5f4f137f3ad30f8c9cc21d4d39e54476583e8306ee2931d5a022cb85b06"

def select_verified_fused_q8(profile,path,digest):
    """Candidate: exact wide Q8 prefill on one verified Mistral artifact.
    All other hardware, models and manual/adapter paths remain unchanged."""
    if (sys.platform!="win32" or digest.lower()!=_FUSED_Q8_SHA or profile.backend!="hybrid"
        or profile.adapter is not None or profile.context!=512 or profile.ram_mib<7168
        or profile.gpu_mib!=2560 or profile.prefill_block!=8 or not profile.nvrtc_pins):return profile
    free,name=probe_gpu()
    if free<3960 or name!="NVIDIA GeForce RTX 2050" or available_ram()<11776*MIB:return profile
    from types import SimpleNamespace
    from .gguf_direct import describe_header
    from .standalone import placement_for
    try:
        if Path(path).stat().st_size>(profile.ram_mib+profile.gpu_mib)*MIB:return profile
        cfg,manifest=describe_header(parse(path),profile.context)
        options=dict(backend="hybrid",ram_mib=profile.ram_mib,gpu_mib=profile.gpu_mib,stream_gpu=True,direct=False,prefetch=False,prefill_block=8)
        plain=placement_for(SimpleNamespace(**options,q8_batch=False),cfg,manifest)
        fused=placement_for(SimpleNamespace(**options,q8_batch=True),cfg,manifest)
        if fused["disk_weights"] or fused["gpu_weights"]!=plain["gpu_weights"]:return profile
    except (MemoryError,ValueError,KeyError,OverflowError,OSError):return profile
    return replace(profile,fused_q8=True,note=profile.note+" Verified eight-position Q8 fused prefill; unchanged physical reserves.")


def installed_native_cpu_runtime():
    """Only the engine's private adjacent directory, never PATH or arbitrary search."""
    if sys.platform!="win32":return None
    prefix=Path(sys.prefix)
    if prefix.name.lower()!="runtime" or Path(sys.executable).parent!=prefix:return None
    folder=prefix.parent/"ggml-cpu"
    return str(folder) if folder.is_dir() and not folder.is_symlink() else None


def select_candidate_native_cpu_q8(profile,path,digest):
    """Select the narrowly qualified corrected route, never the raw Q8 path.

    Installed CPU libraries must be pinned; no network downloads or global
    library searches. Admission remains fail-closed and independent of the GUI.
    """
    from .native_cpu_low_memory import TOTAL_MIB,HOST_PHYSICAL_MIN_MIB,CONTEXT,verify_layout
    folder=os.environ.get("NEURAFLUX_NATIVE_CPU_Q8_RUNTIME") or installed_native_cpu_runtime()
    if (sys.platform!="win32" or not folder or digest.lower()!=_FUSED_Q8_SHA or
        profile.backend!="hybrid" or profile.adapter is not None or profile.context!=CONTEXT or
        profile.ram_mib<TOTAL_MIB or profile.gpu_mib!=2560 or profile.prefill_block!=8 or
        not profile.nvrtc_pins):
        return profile
    free,name=probe_gpu()
    if free<3960 or name!="NVIDIA GeForce RTX 2050" or available_ram()<HOST_PHYSICAL_MIN_MIB*MIB:
        return profile
    try:
        from .native_cpu_q8 import PINS
        candidate=Path(folder).resolve(strict=True)
        for name,expected in PINS.items():
            f=candidate/name
            if f.is_symlink() or not f.is_file():return profile
            with f.open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:return profile
        verify_layout(path,profile.context)
    except (MemoryError,OSError,ValueError,KeyError,OverflowError):return profile
    return replace(profile,ram_mib=TOTAL_MIB,fused_q8=True,adaptive_stream_lookup=False,native_cpu_runtime=str(candidate),
                   note="Qualified residual-corrected CPU/GPU Q8 route on this exact model and GPU; no cache or draft, unchanged reserves. Floating-point results may differ.")


def select_verified_dual_13b(profile,path,digest):
    """Explicit locally provisioned mirror, no copying or automatic downloads.

    Call only after hashing, for automatic base-model selections. Missing or
    refused optional assets leave the original safe profile intact.
    """
    pack=os.environ.get("NEURAFLUX_DUAL_NVME_PACK")
    if not pack or sys.platform!="win32" or profile.adapter is not None or profile.backend!="hybrid":return profile
    from .dual_route_13b import SHA,INDEX_SHA,TOTAL,GPU,CONTEXT,PHYSICAL,LOW_TOTAL,choose_dual_total,verify_mirror_payload,verify_cpu_runtime,physical_disk_numbers,_regular_path
    if digest.lower()!=SHA:return profile
    runtime=os.environ.get("NEURAFLUX_DUAL_NVME_CPU_RUNTIME") or installed_native_cpu_runtime()
    try:
        import shutil
        from .gguf import parse
        free,name=probe_gpu()
        if not runtime or not profile.nvrtc_pins or profile.gpu_mib!=GPU or profile.ram_mib<TOTAL or free<3960 or name!="NVIDIA GeForce RTX 2050" or available_ram()<PHYSICAL*MIB:
            raise ValueError("hardware or native runtime not admitted")
        if parse(path)["metadata"]["llama.context_length"]<CONTEXT:raise ValueError("context not admitted")
        pack=_regular_path(pack,directory=True);runtime=_regular_path(runtime,directory=True)
        _regular_path(pack/"tails.bin")
        if shutil.disk_usage(pack).free<15*2**30 or physical_disk_numbers(path)&physical_disk_numbers(pack):raise ValueError("independent mirror or disk reserve unavailable")
        verify_cpu_runtime(runtime);verify_mirror_payload(pack)
        import time
        samples=[]
        for i in range(6):
            samples.append(available_ram())
            if i<5 and profile.ram_mib>=LOW_TOTAL:time.sleep(.2)
        total=choose_dual_total(profile.ram_mib,samples)
    except (OSError,ValueError,MemoryError,KeyError,OverflowError,RuntimeError):
        return replace(profile,note=profile.note+" Optional 13B dual-drive route not admitted; standard profile selected.")
    return replace(profile,context=CONTEXT,ram_mib=total,gpu_mib=GPU,prefill_block=8,adaptive_stream_lookup=False,
                   fused_q8=True,native_cpu_runtime=None,dual_nvme=(str(pack),INDEX_SHA,str(runtime)),deadline_s=max(150,profile.deadline_s),
                   note="Verified 13B dual-drive accelerator selected; exact local mirror and CPU library pins; live admission required.")


def select_verified_yi34b(profile,path,digest):
    """Explicit locally provisioned profile; ordinary safe profile on refusal."""
    source=os.environ.get('NEURAFLUX_YI34B_PROFILE')
    if not source or sys.platform!='win32' or profile.backend!='hybrid':return profile
    from .yi34b_route import TARGET_SHA,TOTAL,GPU,CONTEXT,PHYSICAL,read_config,gpu_sample,physical_disk_numbers,profile_total,admit_compact_adapter,TRAINED_ADAPTER_MIB
    if digest.lower()!=TARGET_SHA:return profile
    try:
        config=read_config(source);total=profile_total(config)
        adapter=profile.adapter
        if adapter is not None:
            if config['policy']!='compact7':return profile
            if admit_compact_adapter(adapter[0],adapter[1])>TRAINED_ADAPTER_MIB*MIB:return profile
            adapter=(adapter[0],adapter[1],TRAINED_ADAPTER_MIB);total+=TRAINED_ADAPTER_MIB
        v,t,u=gpu_sample()
        if profile.ram_mib<total or profile.gpu_mib<GPU or not profile.nvrtc_pins or available_ram()<(total+4900)*MIB or v<3960 or t>62 or u>15 or physical_disk_numbers(path)&physical_disk_numbers(config['pack']):raise MemoryError('Yi34B admission')
    except (OSError,ValueError,MemoryError,KeyError,OverflowError,RuntimeError,subprocess.SubprocessError):
        return replace(profile,note=profile.note+' Optional Yi34B accelerator not admitted; standard profile selected.')
    return replace(profile,context=CONTEXT,ram_mib=total,gpu_mib=GPU,prefill_block=16,adaptive_stream_lookup=True,fused_q8=False,native_cpu_runtime=None,dual_nvme=None,adapter=adapter,yi34b_config=str(Path(source).resolve()),deadline_s=max(600,profile.deadline_s),note='Experimental exact Yi34B dual-drive acceleration; CPU draft and live memory/thermal guards, local assets only.'+(' Qualified local LoRA overlay.' if adapter else ''))


def select_verified_compact13(profile,path,digest):
    source=os.environ.get('NEURAFLUX_COMPACT13_PROFILE')
    if not source or sys.platform!='win32' or profile.backend!='hybrid':return profile
    from .compact13_route import TARGET_SHA,TOTAL,GPU,CONTEXT,PHYSICAL,read_config,gpu_sample,physical_disk_numbers,admit_compact_adapter,TRAINED_ADAPTER_MIB
    if digest.lower()!=TARGET_SHA:return profile
    try:
        config=read_config(source);v,t,u=gpu_sample();adapter=profile.adapter;total=TOTAL
        if adapter is not None:
            if admit_compact_adapter(adapter[0],adapter[1])>TRAINED_ADAPTER_MIB*MIB:return profile
            adapter=(adapter[0],adapter[1],TRAINED_ADAPTER_MIB);total+=TRAINED_ADAPTER_MIB
        ram_free=available_ram()//MIB
        reasons=[]
        if profile.ram_mib<total:reasons.append(f'automatic host cap {profile.ram_mib} < {total} MiB')
        if profile.gpu_mib<GPU or not profile.nvrtc_pins:reasons.append('GPU payload or SDK pin unavailable')
        if ram_free<PHYSICAL:reasons.append(f'physical RAM {ram_free} < {PHYSICAL} MiB')
        if v<3960:reasons.append(f'free VRAM {v:.0f} < 3960 MiB')
        if t>62:reasons.append(f'GPU {t:.1f} > 62 C before loading')
        if u>15:reasons.append(f'GPU utilization {u:.0f} > 15%')
        if reasons:return replace(profile,note=profile.note+' Optional 13B compact accelerator not admitted: '+', '.join(reasons)+'. Standard profile selected.')
        if physical_disk_numbers(path)&physical_disk_numbers(config['pack']):raise ValueError('13B compact independent drive required')
    except (OSError,ValueError,MemoryError,KeyError,OverflowError,RuntimeError,subprocess.SubprocessError):
        return replace(profile,note=profile.note+' Optional 13B compact accelerator not admitted; standard profile selected.')
    return replace(profile,context=CONTEXT,ram_mib=total,gpu_mib=GPU,prefill_block=8,adaptive_stream_lookup=True,fused_q8=False,native_cpu_runtime=None,dual_nvme=None,adapter=adapter,compact13_config=str(Path(source).resolve()),deadline_s=max(600,profile.deadline_s),note='Experimental exact OpenLLaMA 13B dual-drive compact acceleration; CPU draft and live memory/thermal guards, local assets only.'+(' Qualified local LoRA overlay.' if adapter else ''))
