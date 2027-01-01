"""Read-only, bounded local GGUF catalog and pre-load hardware estimate.

Only files in the explicitly chosen directory are inspected; no recursive walk,
network, weight hashing, loading or downloading. Header-only estimates are not
an integrity or runtime admission claim. The actual loader revalidates both.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import os
import sys
from .gguf import parse
from .gguf_direct import describe_header
from .auto_profile import auto_profile,probe_gpu,installed_nvrtc
from .standalone import MIB,available_ram,placement_for


@dataclass(frozen=True)
class CatalogEntry:
    path: Path
    size_mib: int
    architecture: str
    quants: str
    context: int
    gpu_mib: int
    ram_mib: int
    disk_mib: int
    status: str
    reason: str


def inspect_model(path, *, available_bytes, gpu_info, nvrtc_path):
    p=Path(path);size=p.stat().st_size
    architecture='?';quants='?';context=0
    try:
        h=parse(p);architecture=str(h['metadata'].get('general.architecture','?'))[:80]
        # Profile includes hardware and conservative static reserve checks.
        prof=auto_profile(p,available_bytes=available_bytes,gpu_info=gpu_info,nvrtc_path=nvrtc_path)
        context=prof.context;cfg,manifest=describe_header(h,context)
        quants='/'.join(sorted({t['kind'] for t in manifest['tensors'].values() if len(t['shape'])==2}))
        stream=prof.gpu_mib>0 and size>prof.gpu_mib*MIB
        direct=stream and sys.platform=='win32' and size>(prof.gpu_mib+prof.ram_mib)*MIB
        prefer=direct and bool(prof.nvrtc_pins) and size>=16*1024**3
        placement=placement_for(SimpleNamespace(backend='hybrid',ram_mib=prof.ram_mib,gpu_mib=prof.gpu_mib,stream_gpu=stream,direct=direct,prefetch=direct,prefer_pinned_io=prefer,prefill_block=prof.prefill_block),cfg,manifest)
        round_up=lambda n:(n+MIB-1)//MIB
        return CatalogEntry(p,round_up(size),architecture,quants,context,round_up(placement['gpu_weights']),round_up(placement['ram_weights']),round_up(placement['disk_weights']),'Estimated fit','Header verified; file SHA-256 and live reserves checked at load.')
    except MemoryError as e:return CatalogEntry(p,(size+MIB-1)//MIB,architecture,quants,context,0,0,0,'Not enough memory',str(e)[:160])
    except (ValueError,KeyError,OverflowError,OSError) as e:return CatalogEntry(p,(size+MIB-1)//MIB,architecture,quants,context,0,0,0,'Unsupported or invalid',str(e)[:160])


def scan_folder(folder, *, limit=64, available_bytes=None, gpu_info=None, nvrtc_path=None):
    if type(limit) is not int or not 1<=limit<=128:raise ValueError('catalog bound')
    root=Path(folder).resolve(strict=True)
    if not root.is_dir():raise ValueError('Choose a model directory')
    # Snapshot hardware once for comparable estimates and avoid waking the GPU
    # repeatedly. No guarantees if another process consumes memory later.
    available_bytes=available_ram() if available_bytes is None else available_bytes
    gpu_info=probe_gpu() if gpu_info is None else gpu_info
    nvrtc_path=installed_nvrtc() if nvrtc_path is None else nvrtc_path
    paths=[];truncated=False
    with os.scandir(root) as items:
        for item in items:
            if not item.name.lower().endswith('.gguf') or not item.is_file(follow_symlinks=False):continue
            p=Path(item.path)
            if p.is_symlink() or p.resolve().parent!=root:continue
            if len(paths)>=limit:truncated=True;break
            paths.append(p)
    entries=[]
    for p in sorted(paths,key=lambda p:p.name.casefold()):
        try:entries.append(inspect_model(p,available_bytes=available_bytes,gpu_info=gpu_info,nvrtc_path=nvrtc_path))
        except OSError:continue # file may disappear during scan; actual load revalidates
    return entries,truncated
