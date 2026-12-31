"""Conservative, inspectable automatic hardware admission for the native studio.

Every selection still passes the engine's hash, architecture, placement and
live memory guards. CUDA is optional and only admitted with an existing SDK.
"""
from dataclasses import dataclass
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
    return AutoProfile(context,ram,gpu,nvrtc if gpu else "","hybrid",600 if model.stat().st_size>(ram+gpu)*MIB else 120,note,pins if gpu else None)
