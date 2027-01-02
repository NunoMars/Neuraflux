"""Explicit qualified 13B serving route; no automatic pack creation."""
import ctypes as C,hashlib,json,shutil,struct,sys
from pathlib import Path
from contextlib import contextmanager
from .dual_nvme_gguf import DualNvmeGGUF,DualNvmeCuda,_regular_path
from .native_cpu_q8 import NativeCPUQ8GGUF
from .native_cpu_low_memory import tier_digest
from .packed import ALIGN,align
MIB=2**20
SHA="fad86df69188f5748f42d4e1b7f32f6bfb7291caf84803cf3e7c33b94bd3e1f3"
INDEX_SHA="f12cfb0fa30ba62ade424ab4109b64f133d327560c1448794f09602124a87d0e"
OLD_TIER="baa280f8a4b46748de700065b8f802cb23a57843b0d665dfb9c714a167ccb27e"
TIER="4b08fa12f94448d5bf128382a864ce59c27a9de11bba6472bd967e8b997e1005"
TOTAL=7680;PAYLOAD=6656;PHYSICAL=12800;GPU=2560;CONTEXT=512
EXPECTED=dict(ram_weights=5334077440,disk_weights=6010634240,gpu_weights=2485862400,host_working_upper=1618132992,gpu_scratch=174263296,batch_scratch_bytes=733184)
EXPANDED_TOTAL=8960;EXPANDED_PAYLOAD=7936;EXPANDED_PHYSICAL=13860
LOW_TOTAL=8448;LOW_PAYLOAD=7424;LOW_PHYSICAL=13348
PROFILES={
 TOTAL:dict(payload=PAYLOAD,physical=PHYSICAL,tier=TIER,expected=EXPECTED,graphs=107,weight_bytes=5158338560,stripes=54,active_payload=2030469120),
 LOW_TOTAL:dict(payload=LOW_PAYLOAD,physical=LOW_PHYSICAL,tier="d9d8f3e3a30f6d4a99926028f9afb0bce0ab8c4f114ed5b6d60125c35df6d023",expected=dict(ram_weights=6166487040,disk_weights=5178224640,gpu_weights=2485862400,host_working_upper=1618132992,gpu_scratch=174263296,batch_scratch_bytes=733184),graphs=125,weight_bytes=5991137280,stripes=47,active_payload=1767260160),
 EXPANDED_TOTAL:dict(payload=EXPANDED_PAYLOAD,physical=EXPANDED_PHYSICAL,tier="fdfeb8739ef85a9a6c10914e0c0e04998e69ca0c8f9c6640c46e197d0dfc8d6b",expected=dict(ram_weights=6682152960,disk_weights=4662558720,gpu_weights=2485862400,host_working_upper=1618132992,gpu_scratch=174263296,batch_scratch_bytes=733184),graphs=135,weight_bytes=6506414080,stripes=42,active_payload=1579253760),
}

def choose_dual_total(profile_cap,samples):
    """Only previously qualified layouts; co-resident graph reserve included."""
    if type(profile_cap) is not int or len(samples)!=6 or any(type(x) is not int or x<0 for x in samples):raise ValueError("six physical observations required")
    floor=min(samples)//MIB
    admitted=[t for t,p in PROFILES.items() if t<=profile_cap and floor>=p['physical']]
    if not admitted:raise MemoryError("13B physical admission")
    return max(admitted)


@contextmanager
def dual_host_load_reservation():
    """One host-wide dual-drive model construction at a time, before admission.

    An abandoned lock is acquired normally; RAM is rechecked by the new owner.
    A second process fails closed rather than planning against unallocated RAM.
    The lock is released after construction, when allocations are observable.
    """
    if sys.platform!="win32":raise ValueError("requires Windows dual host reservation")
    k=C.WinDLL('kernel32',use_last_error=True)
    k.CreateMutexW.argtypes=[C.c_void_p,C.c_int,C.c_wchar_p];k.CreateMutexW.restype=C.c_void_p
    k.WaitForSingleObject.argtypes=[C.c_void_p,C.c_uint32];k.WaitForSingleObject.restype=C.c_uint32
    k.ReleaseMutex.argtypes=[C.c_void_p];k.ReleaseMutex.restype=C.c_int
    k.CloseHandle.argtypes=[C.c_void_p];k.CloseHandle.restype=C.c_int
    h=k.CreateMutexW(None,False,r"Global\NeurafluxDual13BHostLoad-v1")
    if not h:raise MemoryError("13B dual host reservation unavailable")
    acquired=False
    try:
        acquired=k.WaitForSingleObject(h,0) in (0,0x80)
        if not acquired:raise MemoryError("13B dual host reservation busy")
        yield
    finally:
        if acquired:k.ReleaseMutex(h)
        k.CloseHandle(h)

def physical_disk_numbers(path):
    """Authenticated local drive-letter volumes must have disjoint physical extents."""
    p=Path(path).resolve(strict=True);drive=p.drive
    if sys.platform!="win32" or len(drive)!=2 or drive[1]!=":":raise ValueError("requires local Windows volume")
    k=C.WinDLL('kernel32',use_last_error=True)
    k.CreateFileW.argtypes=[C.c_wchar_p,C.c_uint32,C.c_uint32,C.c_void_p,C.c_uint32,C.c_uint32,C.c_void_p];k.CreateFileW.restype=C.c_void_p
    k.DeviceIoControl.argtypes=[C.c_void_p,C.c_uint32,C.c_void_p,C.c_uint32,C.c_void_p,C.c_uint32,C.POINTER(C.c_uint32),C.c_void_p];k.DeviceIoControl.restype=C.c_int
    k.CloseHandle.argtypes=[C.c_void_p]
    h=k.CreateFileW('\\\\.\\'+drive,0,7,None,3,0,None)
    if h==C.c_void_p(-1).value:raise OSError("volume identity unavailable")
    try:
        b=C.create_string_buffer(1024);n=C.c_uint32()
        if not k.DeviceIoControl(h,0x560000,None,0,b,len(b),C.byref(n),None):raise OSError("volume extents unavailable")
        raw=b.raw[:n.value];count=struct.unpack_from('<I',raw)[0] if len(raw)>=8 else 0
        if not 1<=count<=32 or len(raw)<8+24*count:raise ValueError("bounded volume extent geometry")
        return frozenset(struct.unpack_from('<I',raw,8+24*i)[0] for i in range(count))
    finally:k.CloseHandle(h)


def source_document(pack):
    p=_regular_path(Path(pack)/"index.json")
    with p.open('rb') as f:raw=f.read(256*1024+1)
    if len(raw)>256*1024 or hashlib.sha256(raw).hexdigest()!=INDEX_SHA:raise ValueError("immutable stripe index mismatch")
    idx=json.loads(raw);tiers=idx["tiers"]
    if idx["source_sha256"]!=SHA or tier_digest(tiers)!=OLD_TIER:raise ValueError("stripe source identity")
    return idx


def source_tiers(pack):return source_document(pack)["tiers"]


def verify_cpu_runtime(runtime):
    from .native_cpu_q8 import PINS
    runtime=_regular_path(runtime,directory=True)
    for name,expected in PINS.items():
        with _regular_path(runtime/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:raise ValueError("unverified CPU library")
    return runtime


def verify_tail_bytes(file,index):
    if file.stat().st_size!=index["payload"]:raise ValueError("stripe payload size")
    with file.open("rb") as src:
        for r in index["tensors"].values():
            src.seek(r["offset"]);left=r["tail"];digest=hashlib.sha256()
            while left:
                b=src.read(min(left,4*MIB))
                if not b:raise IOError("short mirror tail")
                digest.update(b);left-=len(b)
            padding=align(r["tail"])-r["tail"];pad=src.read(padding)
            if digest.hexdigest()!=r["sha256"] or len(pad)!=padding or any(pad):raise ValueError("mirror payload verification")


def verify_mirror_payload(pack):
    # Preflight only; the engine independently verifies its opened read-only handle.
    idx=source_document(pack);verify_tail_bytes(_regular_path(Path(pack)/"tails.bin"),idx)


def admit(args):
    from .auto_profile import available_ram,probe_gpu
    if args.cmd not in ("generate","serve") or sys.platform!="win32" or args.sha256!=SHA or args.context!=CONTEXT or args.ram_mib not in PROFILES or args.gpu_mib!=GPU or args.backend!="hybrid" or args.prefill_block!=8 or not all((args.stream_gpu,args.direct,args.prefetch,args.batch_prefill,args.q8_batch)):
        raise ValueError("explicit 13B dual route requires pinned Q8 artifact, context512, qualified total host budget, 2560 GPU, direct/prefetch/stream and width8")
    if any(getattr(args,n,None) for n in ("native_cpu_q8","native_draft_model","adapter_dir","adapter_sha","adapter_ram_mib","adapter_gpu_mib","borrow_disk","pinned_io","prefer_pinned_io","lookup","cpu_q4_block","verified_stream_lookup","adaptive_stream_lookup","token_only")):
        raise ValueError("13B dual route cannot combine with other experimental routes")
    if not all(getattr(args,name,False) for name in ("prefix_cache","retain_generated_prefix","tail_prefill_head")):
        raise ValueError("13B dual route requires exact retained-prefix and tail head profile")
    if args.dual_nvme_index_sha!=INDEX_SHA or not args.nvrtc_sha256 or not args.nvrtc_builtins_sha256:raise ValueError("explicit verified index and NVRTC pins required")
    pack=_regular_path(args.dual_nvme_pack,directory=True);runtime=_regular_path(args.dual_nvme_cpu_runtime,directory=True)
    _regular_path(pack/'tails.bin');source_tiers(pack);verify_cpu_runtime(runtime)
    if shutil.disk_usage(pack).free<15*2**30:raise MemoryError("dual NVMe disk reserve")
    if physical_disk_numbers(args.model)&physical_disk_numbers(pack):raise ValueError("mirror and source must use disjoint physical disks")
    free,name=probe_gpu()
    if free<3960 or name!="NVIDIA GeForce RTX 2050" or available_ram()<PROFILES[args.ram_mib]["physical"]*MIB:raise MemoryError("13B physical admission")
    args.dual_nvme_pack=pack;args.dual_nvme_cpu_runtime=runtime


def placement_extra(manifest,base_work):
    specs=manifest['tensors'];largest=max(r['bytes'] for r in specs.values());q=max(r['bytes'] for k,r in specs.items() if r['kind']=='q8_0' and k!='embed' and len(r['shape'])==2);tail=q-(q//2)//ALIGN*ALIGN
    return max(base_work,2*align(largest+ALIGN))+2*align(tail+ALIGN)+4*MIB


class NativeDual13B(NativeCPUQ8GGUF,DualNvmeGGUF):
    def __init__(self,*args,**kwargs):
        budget=kwargs.get("ram_budget")
        if type(budget) is not int or budget%MIB or budget//MIB+1024 not in PROFILES:raise ValueError("13B payload budget not qualified")
        profile=PROFILES[budget//MIB+1024]
        super().__init__(*args,**kwargs)
        try:
            actual={k:v for k,v in vars(self.plan).items() if k!='tiers'};actual['batch_scratch_bytes']=self.batch_scratch_bytes
            if actual!=profile["expected"] or tier_digest(self.plan.tiers)!=profile["tier"]:raise ValueError("13B actual placement changed")
            if len(self.cpu_graphs)!=profile["graphs"] or sum(g.a.nbytes for g in self.cpu_graphs.values())!=profile["weight_bytes"]:raise ValueError("13B native graph set changed")
            if not self.correct_q8_residual or self.stripe_payload!=2368880640 or self.stripe_active_payload!=profile["active_payload"] or len(self.stripe_index)!=profile["stripes"] or self.stripe_manifest_sha!=INDEX_SHA:raise ValueError("13B immutable stripe mismatch")
            self.stripe_enabled=True
        except BaseException:self.close();raise


def copy_verified_tails(source,destination,manifest,index,raw,*,reserve=15*2**30,selection=None,cap=3*2**30):
    """Write only into a new directory; publish index last, after exact verification.

    No source file or preexisting destination is modified. Partial outputs are
    deliberately not admitted (index absent); clean up only files created here.
    """
    from .dual_nvme_gguf import stripe_selection
    records,payload=(selection or stripe_selection)(manifest,index["tiers"],cap)
    if payload!=index["payload"] or set(records)!=set(index["tensors"]):raise ValueError("mirror geometry mismatch")
    for key,r in records.items():
        expected=index["tensors"][key]
        if set(expected)!=set(r)|{"sha256"} or any(expected[k]!=v for k,v in r.items()):raise ValueError("mirror extent mismatch")
    if destination.exists() or shutil.disk_usage(destination.parent).free<reserve+payload+len(raw):raise ValueError("destination must be new with required free-space reserve")
    destination.mkdir(exist_ok=False)
    tails=destination/"tails.bin"; index_path=destination/"index.json"
    created=[]
    try:
        with source.open("rb") as src,tails.open("xb") as dst:
            created.append(tails)
            for k,r in records.items():
                if shutil.disk_usage(destination).free<reserve+payload-dst.tell()+len(raw):raise MemoryError("mirror free-space reserve")
                if dst.tell()!=r["offset"]:raise ValueError("mirror offset mismatch")
                src.seek(manifest["tensors"][k]["offset"]+r["cut"]);left=r["tail"];digest=hashlib.sha256()
                while left:
                    if shutil.disk_usage(destination).free<reserve+payload-dst.tell()+len(raw):raise MemoryError("mirror free-space reserve")
                    b=src.read(min(left,4*MIB))
                    if not b:raise IOError("short model tail")
                    dst.write(b);digest.update(b);left-=len(b)
                if digest.hexdigest()!=index["tensors"][k]["sha256"]:raise ValueError("model tail pin mismatch")
                dst.write(bytes(align(r["tail"])-r["tail"]))
            dst.flush()
            import os
            os.fsync(dst.fileno())
        if tails.stat().st_size!=payload:raise ValueError("copied mirror size")
        with tails.open("rb") as src:
            for k,r in records.items():
                src.seek(r["offset"]);left=r["tail"];digest=hashlib.sha256()
                while left:
                    b=src.read(min(left,4*MIB))
                    if not b:raise IOError("short mirror tail")
                    digest.update(b);left-=len(b)
                if digest.hexdigest()!=index["tensors"][k]["sha256"] or any(src.read(align(r["tail"])-r["tail"])):raise ValueError("copied mirror verification")
        with index_path.open("xb") as f:
            created.append(index_path);f.write(raw);f.flush();os.fsync(f.fileno())
    except BaseException:
        # Do not recursively delete, and do not remove an unexpected object.
        for f in reversed(created):
            if f.is_file() and not f.is_symlink():f.unlink()
        try:destination.rmdir()
        except OSError:pass
        raise
    return payload


def prepare_mirror(model,destination):
    """Local user-invoked preparation, with immutable metadata distributed in the app."""
    from importlib.resources import files
    from .gguf_direct import describe
    if sys.platform!="win32":raise ValueError("The qualified 13B dual-drive route is Windows-only")
    source=_regular_path(model);target=Path(destination).absolute()
    parent=_regular_path(target.parent,directory=True)
    if target.exists() or target.is_symlink() or physical_disk_numbers(source)&physical_disk_numbers(parent):raise ValueError("Select a new folder on a distinct physical disk")
    raw=files("inference_engine").joinpath("dual_13b_index.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=INDEX_SHA:raise ValueError("bundled stripe index pin mismatch")
    index=json.loads(raw)
    if index["source_sha256"]!=SHA or tier_digest(index["tiers"])!=OLD_TIER or index["payload"]!=2368880640:raise ValueError("bundled stripe identity")
    if shutil.disk_usage(parent).free<15*2**30+index["payload"]+len(raw):raise MemoryError("Mirror preparation requires 15 GiB free after the copy")
    _,manifest=describe(source,SHA,CONTEXT)
    return copy_verified_tails(source,target,manifest,index,raw)
