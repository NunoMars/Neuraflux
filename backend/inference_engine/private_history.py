"""Atomic private transcript exports. A chosen path receives a replacement file
only after the new private contents have been written and flushed.
"""
import os,secrets,stat,sys,tempfile
from pathlib import Path


def _windows_private_file(directory):
    import ctypes as c
    from ctypes import wintypes as w
    import msvcrt
    k=c.WinDLL("kernel32",use_last_error=True);a=c.WinDLL("advapi32",use_last_error=True)
    k.GetCurrentProcess.restype=w.HANDLE;k.CloseHandle.argtypes=[w.HANDLE];k.LocalFree.argtypes=[c.c_void_p];k.LocalFree.restype=c.c_void_p
    a.OpenProcessToken.argtypes=[w.HANDLE,w.DWORD,c.POINTER(w.HANDLE)];a.OpenProcessToken.restype=w.BOOL
    a.GetTokenInformation.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD,c.POINTER(w.DWORD)];a.GetTokenInformation.restype=w.BOOL
    a.ConvertSidToStringSidW.argtypes=[c.c_void_p,c.POINTER(c.c_void_p)];a.ConvertSidToStringSidW.restype=w.BOOL
    a.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes=[w.LPCWSTR,w.DWORD,c.POINTER(c.c_void_p),c.POINTER(w.DWORD)];a.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype=w.BOOL
    class SA(c.Structure):_fields_=[("length",w.DWORD),("descriptor",c.c_void_p),("inherit",w.BOOL)]
    k.CreateFileW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,c.POINTER(SA),w.DWORD,w.DWORD,w.HANDLE];k.CreateFileW.restype=w.HANDLE
    token=w.HANDLE();sid_text=c.c_void_p();descriptor=c.c_void_p()
    if not a.OpenProcessToken(k.GetCurrentProcess(),8,c.byref(token)):raise c.WinError(c.get_last_error())
    try:
        needed=w.DWORD();a.GetTokenInformation(token,1,None,0,c.byref(needed))
        if not needed.value:raise c.WinError(c.get_last_error())
        buf=c.create_string_buffer(needed.value)
        if not a.GetTokenInformation(token,1,buf,needed.value,c.byref(needed)):raise c.WinError(c.get_last_error())
        sid=c.cast(buf,c.POINTER(c.c_void_p))[0]
        if not a.ConvertSidToStringSidW(sid,c.byref(sid_text)):raise c.WinError(c.get_last_error())
        owner=c.wstring_at(sid_text);sddl=f"O:{owner}D:P(A;;FA;;;{owner})"
        if not a.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl,1,c.byref(descriptor),None):raise c.WinError(c.get_last_error())
        attrs=SA(c.sizeof(SA),descriptor,False)
        for _ in range(10):
            path=directory/(".neuraflux-"+secrets.token_hex(16)+".tmp")
            handle=k.CreateFileW(str(path),0x40000000,0,c.byref(attrs),1,0x80,None)
            if handle not in (None,c.c_void_p(-1).value):
                try:return msvcrt.open_osfhandle(handle,os.O_WRONLY|os.O_BINARY),path
                except OSError:k.CloseHandle(handle);path.unlink(missing_ok=True);raise
            if c.get_last_error() not in (80,183):raise c.WinError(c.get_last_error())
        raise OSError("private temporary transcript collision")
    finally:
        if descriptor.value:k.LocalFree(descriptor)
        if sid_text.value:k.LocalFree(sid_text)
        k.CloseHandle(token)


def save_private_atomic(path,raw):
    target=Path(path);directory=target.parent.resolve(strict=True);target=directory/target.name
    if target.is_symlink() or (target.exists() and not target.is_file()):raise ValueError("Transcript destination must be a regular file, not a link")
    if sys.platform=="win32":fd,temp=_windows_private_file(directory)
    else:
        fd,name=tempfile.mkstemp(prefix=".neuraflux-",suffix=".tmp",dir=directory);temp=Path(name)
    try:
        with os.fdopen(fd,"wb") as stream:
            if sys.platform!="win32":os.fchmod(stream.fileno(),stat.S_IRUSR|stat.S_IWUSR)
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        # Same directory: replacement is atomic, and source ACL/mode is retained.
        os.replace(temp,target)
        if os.name!="nt":
            directory_fd=os.open(directory,os.O_RDONLY|getattr(os,"O_DIRECTORY",0))
            try:os.fsync(directory_fd)
            finally:os.close(directory_fd)
    finally:
        if temp.exists():temp.unlink()
