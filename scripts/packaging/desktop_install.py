"""Install the unpacked Linux desktop bundle into user space; no sudo."""
import argparse
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox

HERE=Path(__file__).resolve().parent
VERSION=(HERE/"VERSION").read_text(encoding="ascii").strip()
if not VERSION or any(c not in "0123456789." for c in VERSION):raise ValueError("Invalid version")
MARKER=".neuraflux-install-v1"


def safe_under(root,rel):
    path=root/rel
    if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():raise ValueError("Unsafe install path")
    current=path.parent
    while current!=root:
        if current.is_symlink() or current==current.parent:raise ValueError("Unsafe install directory")
        current=current.parent
    return path


def desktop_path():
    root=Path(os.environ.get("XDG_DATA_HOME",str(Path.home()/".local/share")))
    return root/"applications"/f"neuraflux-{VERSION}.desktop"


def desktop_contents(root):
    # Desktop Entry escaped for Exec double quotes and field codes.
    def escape(value):return str(value).replace("\\","\\\\").replace('"','\\"').replace("`","\\`").replace("$","\\$").replace("%","%%")
    return f'[Desktop Entry]\nName=Neuraflux {VERSION}\nComment=Private local AI studio\nExec="{escape(root/"neuraflux-launch")}"\nIcon={root/"neuraflux-logo.png"}\nTerminal=false\nType=Application\nCategories=Development;Science;\n'


def install(root,shortcuts):
    if root.exists() or root.is_symlink():raise FileExistsError(f"Destination already exists: {root}")
    root.parent.mkdir(parents=True,exist_ok=True)
    if root.parent.is_symlink():raise RuntimeError("Installation parent must not be a symlink")
    for path in HERE.rglob("*"):
        if path.is_symlink():raise ValueError("Bundle contains a symlink")
    shutil.copytree(HERE,root)
    entries=[p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    (root/MARKER).write_text(f"Neuraflux {VERSION}\n"+"\n".join(sorted(entries))+"\n",encoding="utf-8")
    if shortcuts:
        shortcut=desktop_path()
        shortcut.parent.mkdir(parents=True,exist_ok=True)
        with shortcut.open("x",encoding="utf-8") as file:file.write(desktop_contents(root))


def uninstall(root,shortcuts):
    marker=safe_under(root,MARKER)
    lines=marker.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0]!=f"Neuraflux {VERSION}":raise ValueError("Not a recognized installation")
    paths=[safe_under(root,line) for line in lines[1:]]
    dirs=set()
    for path in paths:
        current=path.parent
        while current!=root:
            dirs.add(current);current=current.parent
    if shortcuts:
        shortcut=desktop_path()
        if shortcut.is_file() and not shortcut.is_symlink() and shortcut.read_text(encoding="utf-8")==desktop_contents(root):shortcut.unlink()
    for path in paths:
        if path.is_file():path.unlink()
    marker.unlink()
    for path in sorted(dirs,key=lambda p:len(p.parts),reverse=True):
        if path.is_dir() and not any(path.iterdir()):path.rmdir()
    if root.is_dir() and not any(root.iterdir()):root.rmdir()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("install","uninstall"))
    parser.add_argument("--quiet",action="store_true")
    parser.add_argument("--test-directory",type=Path)
    args=parser.parse_args()
    default=Path.home()/".local/opt"/f"neuraflux-{VERSION}"
    destination=(args.test_directory or default).absolute() if args.action=="install" else HERE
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
                subprocess.Popen([str(destination/"neuraflux-launch")],env=env,start_new_session=True)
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
