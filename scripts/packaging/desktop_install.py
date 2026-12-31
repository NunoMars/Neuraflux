"""Install the unpacked Linux desktop bundle into user space; no sudo."""
import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import messagebox

HERE=Path(__file__).resolve().parent
VERSION=(HERE/"VERSION").read_text(encoding="ascii").strip()
if not VERSION or any(c not in "0123456789." for c in VERSION):raise ValueError("Invalid version")
MARKER=".neuraflux-install-v1"


def safe_under(root,rel):
    path=root/rel
    if root.is_symlink() or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():raise ValueError("Unsafe install path")
    current=path.parent
    while current!=root:
        if current.is_symlink() or current==current.parent:raise ValueError("Unsafe install directory")
        current=current.parent
    return path


def desktop_path():
    root=Path(os.environ.get("XDG_DATA_HOME",str(Path.home()/".local/share")))
    if not root.is_absolute():root=Path.home()/".local/share"
    return root/"applications"/f"neuraflux-{VERSION}.desktop"


def desktop_contents(root):
    # Desktop Entry escaped for Exec double quotes and field codes.
    if any(c in str(root) for c in ("\r","\n","\0")):raise ValueError("Unsafe desktop path")
    def escape(value):return str(value).replace("\\","\\\\").replace('"','\\"').replace("`","\\`").replace("$","\\$").replace("%","%%")
    return f'[Desktop Entry]\nName=Neuraflux {VERSION}\nComment=Private local AI studio\nExec="{escape(root/"neuraflux-launch")}"\nIcon={root/"neuraflux-logo.png"}\nTerminal=false\nType=Application\nCategories=Development;Science;\n'


def publish_directory(staging,root):
    """Atomic no-replace rename; POSIX rename can clobber an existing path."""
    if sys.platform.startswith("linux"):
        libc=ctypes.CDLL(None,use_errno=True)
        rename=getattr(libc,"renameat2",None)
        if rename is None:raise RuntimeError("Safe atomic rename is unavailable on this system")
        rename.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
        rename.restype=ctypes.c_int
        if rename(-100,os.fsencode(staging),-100,os.fsencode(root),1)!=0:
            number=ctypes.get_errno()
            raise OSError(number,os.strerror(number),str(root))
    elif os.name=="nt":
        # Windows rename also refuses an existing target; used by fixture tests.
        os.rename(staging,root)
    else:raise RuntimeError("Safe installation supported on Linux only")


def write_shortcut(shortcut,root):
    """A complete desktop entry or none; never replace an existing file."""
    shortcut.parent.mkdir(parents=True,exist_ok=True)
    fd,path=tempfile.mkstemp(prefix=".neuraflux-desktop-",dir=shortcut.parent)
    temporary=Path(path)
    try:
        with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as file:
            file.write(desktop_contents(root));file.flush();os.fsync(file.fileno())
        publish_directory(temporary,shortcut) # no replace, even if a competitor appeared
    finally:
        temporary.unlink(missing_ok=True)


def validate_shortcut(path):
    if path is None:return None
    if not isinstance(path,str):raise ValueError("Invalid shortcut in manifest")
    result=Path(path)
    if not result.is_absolute() or result.name!=f"neuraflux-{VERSION}.desktop" or result.parent.name!="applications":raise ValueError("Unsafe shortcut path in manifest")
    return result


def remove_shortcut(shortcut,root):
    if shortcut and shortcut.is_file() and not shortcut.is_symlink() and shortcut.read_text(encoding="utf-8")==desktop_contents(root):
        shortcut.unlink()


def owned_paths(root,entries):
    if not isinstance(entries,list) or any(not isinstance(line,str) for line in entries) or MARKER in entries or len(entries)!=len(set(entries)):raise ValueError("Invalid installation file manifest")
    return [safe_under(root,line) for line in entries]


def remove_files(root,entries,extra_dirs=()):
    paths=owned_paths(root,entries)
    dirs={safe_under(root,rel) for rel in extra_dirs}
    for path in paths:
        current=path.parent
        while current!=root:
            dirs.add(current);current=current.parent
    # Refuse unexpected replacement types before disturbing any files.
    for path in paths:
        if path.exists() and not path.is_file():raise ValueError(f"Unexpected installed-file replacement: {path}")
    for path in dirs:
        if path.exists() and (not path.is_dir() or not os.access(path,os.W_OK|os.X_OK)):raise PermissionError(f"Cannot safely remove directory entries: {path}")
    # Keep the actual uninstall entry point and private runtime until the
    # other owned files are removed. A failed operation leaves its marker.
    paths.sort(key=lambda p:(p.name=="uninstall-neuraflux.sh",p.name=="desktop_install.py",p.is_relative_to(root/"runtime")))
    for path in paths:
        if path.is_file():path.unlink()
    for path in sorted(dirs,key=lambda p:len(p.parts),reverse=True):
        if path.is_dir() and not any(path.iterdir()):path.rmdir()


def install(root,shortcuts):
    root=root.absolute()
    if root.exists() or root.is_symlink():raise FileExistsError(f"Destination already exists: {root}")
    if root.resolve().is_relative_to(HERE) or HERE.is_relative_to(root.resolve()):raise ValueError("Bundle and install directories must be separate")
    root.parent.mkdir(parents=True,exist_ok=True)
    if root.parent.is_symlink():raise RuntimeError("Installation parent must not be a symlink")
    root=root.resolve()
    shortcut=validate_shortcut(str(desktop_path())) if shortcuts else None
    if shortcut and (shortcut.exists() or shortcut.is_symlink()):raise FileExistsError(f"Application menu entry already exists: {shortcut}")
    if shortcut:shortcut=validate_shortcut(str(shortcut.parent.resolve()/shortcut.name))
    source_files=[];source_dirs=[]
    for path in HERE.rglob("*"):
        if path.is_symlink():raise ValueError("Bundle contains a symlink")
        rel=path.relative_to(HERE).as_posix()
        if rel==MARKER:raise ValueError("Source must be an unpacked bundle, not an installed copy")
        mode=path.stat(follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode):source_dirs.append(rel)
        elif stat.S_ISREG(mode):source_files.append(rel)
        else:raise ValueError("Bundle contains a non-regular file")
    entries=sorted(source_files)
    staging=Path(tempfile.mkdtemp(prefix=".neuraflux-staging-",dir=root.parent))
    published=False;shortcut_created=False
    try:
        for rel in sorted(source_dirs,key=lambda v:len(Path(v).parts)):
            safe_under(staging,rel).mkdir(exist_ok=True)
        for rel in entries:
            destination=safe_under(staging,rel)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(safe_under(HERE,rel),destination)
        metadata={"format":"neuraflux-install-v2","version":VERSION,"root":str(root),"files":entries,"shortcut":str(shortcut) if shortcut else None}
        with (staging/MARKER).open("x",encoding="utf-8") as file:json.dump(metadata,file,ensure_ascii=False)
        publish_directory(staging,root);published=True
        if shortcut:
            write_shortcut(shortcut,root);shortcut_created=True
    except Exception as original:
        # A concurrent unknown file in the final directory is never erased.
        owned_root=root if published else staging
        try:
            if shortcut_created:remove_shortcut(shortcut,root)
            remove_files(owned_root,entries,source_dirs)
            marker=owned_root/MARKER
            if marker.is_file() and not marker.is_symlink():marker.unlink()
            if owned_root.is_dir() and not any(owned_root.iterdir()):owned_root.rmdir()
        except Exception as rollback:
            raise RuntimeError(f"Installation failed: {original}. Cleanup needs attention at {owned_root}: {rollback}") from original
        raise


def uninstall(root,shortcuts):
    root=root.absolute()
    if root.is_symlink():raise ValueError("Installation directory must not be a symlink")
    root=root.resolve()
    marker=safe_under(root,MARKER)
    raw=marker.read_text(encoding="utf-8")
    if raw.lstrip().startswith("{"):
        document=json.loads(raw)
        if document.get("format")!="neuraflux-install-v2" or document.get("version")!=VERSION or document.get("root")!=str(root):raise ValueError("Not a recognized installation")
        entries=document.get("files")
        shortcut=validate_shortcut(document.get("shortcut"))
    else:
        lines=raw.splitlines()
        if not lines or lines[0]!=f"Neuraflux {VERSION}":raise ValueError("Not a recognized installation")
        entries=lines[1:]
        shortcut=desktop_path() if shortcuts else None
    remove_files(root,entries)
    remove_shortcut(shortcut,root)
    marker.unlink()
    if root.is_dir() and not any(root.iterdir()):root.rmdir()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("install","uninstall"))
    parser.add_argument("--quiet",action="store_true")
    parser.add_argument("--test-directory",type=Path)
    parser.add_argument("--directory",type=Path,help="recover uninstall from an original unpacked bundle")
    args=parser.parse_args()
    default=Path.home()/".local/opt"/f"neuraflux-{VERSION}"
    if args.directory and args.action!="uninstall":parser.error("--directory is only for uninstall")
    destination=(args.test_directory or default).absolute() if args.action=="install" else (args.directory or HERE).absolute()
    shortcuts=destination==default
    gui=None
    try:
        if not args.quiet:
            gui=tk.Tk();gui.withdraw()
            question=f"{args.action.title()} Neuraflux {VERSION}?\n\n{destination}\n\nYour models outside the app directory will not be affected."
            if not messagebox.askyesno("Neuraflux Setup",question):return 0
        if args.action=="install":
            install(destination,shortcuts)
            if gui and messagebox.askyesno("Neuraflux","Installation complete. Start Neuraflux now?"):
                env=os.environ.copy();env.pop("LD_LIBRARY_PATH",None)
                subprocess.Popen([str(destination/"neuraflux-launch")],env=env,start_new_session=True,shell=False)
        else:
            uninstall(destination,shortcuts)
            if gui:messagebox.showinfo("Neuraflux","Application removed. Files that were not installed by Setup have been preserved.")
        return 0
    except Exception as exc:
        if gui:messagebox.showerror("Neuraflux Setup",str(exc))
        else:print(str(exc),file=sys.stderr)
        return 1
    finally:
        if gui:gui.destroy()


if __name__=="__main__":raise SystemExit(main())
