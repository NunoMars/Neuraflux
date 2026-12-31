"""Pin both local NVRTC binary and companion, recheck while holding read locks.
This verifies local binary identity, not vendor provenance. No DLL downloads.
"""
from contextlib import contextmanager,ExitStack
import hashlib,os,re,sys
from pathlib import Path


def runtime_files(path):
    dll=Path(path).resolve(strict=True)
    if not dll.is_file() or not re.fullmatch(r"nvrtc64_.*\.dll",dll.name,re.I) or "builtins" in dll.name.lower():raise ValueError("Invalid NVRTC DLL")
    companions=list(dll.parent.glob("nvrtc-builtins64_*.dll"))
    if len(companions)!=1 or not companions[0].is_file() or companions[0].is_symlink():raise ValueError("NVRTC builtins missing or ambiguous")
    return dll,companions[0]


def calculate_pins(path):
    result=[]
    for file in runtime_files(path):
        with file.open("rb") as stream:result.append(hashlib.file_digest(stream,"sha256").hexdigest())
    return tuple(result)


@contextmanager
def _locked_read(path):
    if sys.platform!="win32":
        with Path(path).open("rb") as stream:yield stream
        return
    import ctypes as c,msvcrt
    from ctypes import wintypes as w
    k=c.WinDLL("kernel32",use_last_error=True)
    k.CreateFileW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,c.c_void_p,w.DWORD,w.DWORD,w.HANDLE];k.CreateFileW.restype=w.HANDLE
    k.CloseHandle.argtypes=[w.HANDLE]
    # FILE_SHARE_READ only: deny writes/deletes until CUDA driver closes.
    handle=k.CreateFileW(str(path),0x80000000,1,None,3,0x80,None)
    if handle in (None,c.c_void_p(-1).value):raise c.WinError(c.get_last_error())
    try:fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    except OSError:k.CloseHandle(handle);raise
    with os.fdopen(fd,"rb") as stream:yield stream


@contextmanager
def pinned_nvrtc(path,pins):
    if not isinstance(pins,(tuple,list)) or len(pins)!=2 or not all(isinstance(p,str) and re.fullmatch(r"[0-9a-f]{64}",p) for p in pins):raise ValueError("Both NVRTC and builtins SHA-256 pins are required")
    files=runtime_files(path)
    with ExitStack() as stack:
        streams=[stack.enter_context(_locked_read(file)) for file in files]
        if [hashlib.file_digest(stream,"sha256").hexdigest() for stream in streams]!=list(pins):raise ValueError("NVRTC runtime or builtins changed after pinning; CUDA load refused")
        yield
