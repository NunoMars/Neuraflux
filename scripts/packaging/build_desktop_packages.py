"""Build Neuraflux online Windows Setup and offline Ubuntu packages.

Inputs must already be installed on the build host. No downloads, model files,
user config or credentials are bundled. Produces Windows setup EXE or Linux
portable tarball and (optional) Debian package. Linux runtime depends on the
target's system libraries; release only on qualified distro/architecture.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile

ROOT=Path(__file__).resolve().parents[2]
SCRIPTS=Path(__file__).resolve().parent
ENGINE=ROOT/"backend/inference_engine"


def run(*args,**kwargs):
    return subprocess.run([str(x) for x in args],check=True,**kwargs)


def copy_filtered(source,dest,exclude=()):
    def ignore(path,names):
        return [name for name in names if name in set(exclude)|{"__pycache__",".git"} or name.endswith((".pyc",".pyo"))]
    shutil.copytree(source,dest,ignore=ignore,symlinks=False,dirs_exist_ok=True)


def version():
    return tomllib.loads((ROOT/"pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def verify_notices(stage):
    root=SCRIPTS/"licenses"
    manifest=json.loads((root/"PROVENANCE.json").read_bytes())
    for name,value in manifest["files"].items():
        path=root/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=value["sha256"]:raise RuntimeError(f"License hash mismatch: {name}")
    copy_filtered(root,stage/"third-party-notices")
    return manifest


def app_payload(stage,packages):
    packages.mkdir(parents=True,exist_ok=True)
    app=packages/"inference_engine";app.mkdir()
    for module in ENGINE.glob("*.py"):
        if not module.name.startswith("test_"):shutil.copy2(module,app/module.name)
    copy_filtered(ENGINE/"gui",app/"gui")
    for filename in ("LICENSE","NOTICE","README.md"):
        shutil.copy2(ROOT/filename,stage/filename)
    shutil.copy2(ENGINE/"gui/neuraflux-logo.ico",stage/"neuraflux-logo.ico")
    shutil.copy2(ENGINE/"gui/neuraflux-logo.png",stage/"neuraflux-logo.png")
    verify_notices(stage)


def runtime(stage,numpy_python):
    """Linux-only local runtime bundle; Windows never redistributes downloaded DLLs."""
    import sysconfig
    if not sys.platform.startswith("linux"):raise RuntimeError("Only Linux builds bundle an existing runtime.")
    if sysconfig.get_config_var("Py_GIL_DISABLED")==1:raise RuntimeError("The tested packaging build uses standard CPython, not the free-threaded ABI.")
    base=Path(sys.base_prefix)
    if sys.version_info[:3]!=(3,15,3):raise RuntimeError("The tested packaging build requires Python 3.15.3.")
    if platform.machine().lower() not in ("amd64","x86_64"):raise RuntimeError("Only x86_64 is qualified.")
    target=stage/"runtime"
    (target/"bin").mkdir(parents=True)
    py=base/"bin/python3.15"
    if not py.is_file():raise RuntimeError("Python runtime prefix must have bin/python3.15.")
    shutil.copy2(py,target/"bin/python3.15")
    (target/"lib").mkdir()
    stdlib=base/"lib/python3.15"
    copy_filtered(stdlib,target/"lib/python3.15",{"site-packages","test","tests","idlelib","ensurepip","venv","pydoc_data"})
    for lib in (base/"lib").glob("libpython3.15*.so*"):
        if lib.is_file():shutil.copy2(lib,target/"lib"/lib.name)
    # Native Tcl/Tk is supplied by the Ubuntu package manager. If a Python
    # installation includes Tcl/Tk scripts under its prefix, include them only
    # with the exact installed license terms, not guessed version notices.
    for folder in ("lib/tcl8.6","lib/tk8.6","lib/tcl9.0","lib/tk9.0","share/tcltk"):
        source=base/folder
        if source.is_dir():
            notices=[p for p in source.rglob("*") if p.is_file() and p.name.lower() in ("license.terms","license","license.txt","copyright")]
            if not notices:raise RuntimeError(f"Bundled Tcl/Tk scripts have no local license terms: {folder}")
            copy_filtered(source,target/folder)
    # Core source license is pinned and mandatory even when setup-python's
    # installed Linux prefix has no LICENSE.txt.
    official=SCRIPTS/"licenses/cpython-3.15.3-LICENSE.txt"
    shutil.copy2(official,target/"LICENSE.txt")
    if (base/"LICENSE.txt").exists():shutil.copy2(base/"LICENSE.txt",target/"installed-runtime-LICENSE.txt")
    packages=target/"lib/python3.15/site-packages"
    packages.mkdir(parents=True,exist_ok=True)
    metadata=run(numpy_python,"-I","-c","import json,numpy,redis; from pathlib import Path; print(json.dumps({'version':numpy.__version__,'site':str(Path(numpy.__file__).resolve().parent.parent),'redis_version':redis.__version__,'redis_site':str(Path(redis.__file__).resolve().parent.parent)}))",capture_output=True,text=True)
    numpy=json.loads(metadata.stdout)
    if numpy["version"]!="2.6.0":raise RuntimeError("The tested installer requires NumPy 2.6.0.")
    origin=Path(numpy["site"])
    if numpy["redis_version"]!="8.2.1" or Path(numpy["redis_site"])!=origin:raise RuntimeError("The tested installer requires redis-py 8.2.1 in the same interpreter.")
    dirs=[origin/"numpy",origin/"numpy.libs",*origin.glob("numpy-2.6.0.dist-info")]
    if not dirs[0].is_dir() or not any(p.name.endswith(".dist-info") for p in dirs):raise RuntimeError("NumPy package or license metadata missing.")
    for src in dirs:
        if src.is_dir():copy_filtered(src,packages/src.name)
    if not any((packages/"numpy-2.6.0.dist-info").rglob("*LICENSE*")):raise RuntimeError("NumPy license not bundled.")
    redis_dirs=[origin/"redis",origin/"redis-8.2.1.dist-info"]
    if not all(p.is_dir() for p in redis_dirs):raise RuntimeError("Redis client or license metadata missing.")
    for src in redis_dirs:copy_filtered(src,packages/src.name)
    if not (packages/"redis-8.2.1.dist-info/licenses/LICENSE").is_file():raise RuntimeError("Redis license not bundled.")
    app_payload(stage,packages)
    return target

def zip_payload(stage,dest):
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(stage.rglob("*")):
            if path.is_file():z.write(path,path.relative_to(stage).as_posix())


# Official b13368 Windows CUDA archive, already verified in the performance lab.
# Only these independently pinned open-source CPU files may enter a candidate installer.
GGML_ARCHIVE_SHA="587ec596e095bfdfa796197e47a8cd7116e580bf654d853f46fa5dd6e4efe70e"
GGML_ARCHIVE_BYTES=229711961
GGML_FILES={
    "ggml-base.dll":("71ece3f497486a5cd3c08893039b0ae44a8eae3833c157b7ef55e475ba3892c1",889344),
    "ggml-cpu-haswell.dll":("f172cffa8600ade4d46d8c0ea403c5f3159b48d589202cfb058a6befd2355c77",1551872),
    "libomp.dll":("1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40",856064),
    "LICENSE-LLVM-OpenMP":("fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4",19741),
}
GGML_MIT_SHA="94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d"


def stage_ggml_cpu(stage,archive):
    """Candidate-only, no downloads; exact signed-off artifact and selected entries."""
    archive=Path(archive)
    if archive.is_symlink() or not archive.is_file() or archive.stat().st_size!=GGML_ARCHIVE_BYTES:
        raise ValueError("unapproved GGML archive size")
    # Read only one authenticated file handle; do not extract arbitrary archive paths.
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=GGML_ARCHIVE_SHA:
            raise ValueError("unapproved GGML archive digest")
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            contents={}
            for name,(digest,size) in GGML_FILES.items():
                listed=[v for v in z.infolist() if v.filename==name]
                if len(listed)!=1 or listed[0].file_size!=size:
                    raise ValueError("unexpected GGML archive entry")
                data=z.read(listed[0])
                if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:
                    raise ValueError("unverified GGML archive entry")
                contents[name]=data
    license_data=(ROOT/"docs/GGML_MIT_LICENSE.txt").read_bytes()
    if hashlib.sha256(license_data).hexdigest()!=GGML_MIT_SHA:raise ValueError("unverified GGML MIT notice")
    folder=stage/"ggml-cpu";folder.mkdir()
    contents["LICENSE-GGML-MIT"]=license_data
    contents["PROVENANCE.json"]=(json.dumps({
        "upstream":"https://github.com/ggml-org/llama.cpp/releases/tag/b13368",
        "source_commit":"7b923e60af99239b876f33c192b736623ab573cf",
        "archive":"llama-b13368-bin-win-cuda-13.5-x64.zip",
        "archive_size":GGML_ARCHIVE_BYTES,"archive_sha256":GGML_ARCHIVE_SHA,
        "files":{name:{"sha256":hashlib.sha256(data).hexdigest(),"size":len(data)}
                 for name,data in sorted(contents.items())},
        "licenses":{"GGML":"LICENSE-GGML-MIT","LLVM OpenMP":"LICENSE-LLVM-OpenMP"}
    },indent=2,sort_keys=True)+"\n").encode("utf-8")
    for name,data in contents.items():(folder/name).write_bytes(data)
    return folder


def verify_windows_binaries(stage,approved_cpu=False):
    for p in stage.rglob("*"):
        if not p.is_file():continue
        rel=p.relative_to(stage)
        if p.suffix.lower() not in (".dll",".pyd",".whl") and p.name.lower() not in ("python.exe","pythonw.exe"):continue
        value=GGML_FILES.get(p.name) if approved_cpu and rel.parent==Path("ggml-cpu") and p.suffix.lower()==".dll" else None
        if value is None or p.is_symlink() or p.stat().st_size!=value[1] or hashlib.sha256(p.read_bytes()).hexdigest()!=value[0]:
            raise RuntimeError(f"Unexpected third-party binary in Windows payload: {rel}")


def build_windows(stage,output,temp,ggml_cpu_archive=None):
    csc=Path(os.environ.get("WINDIR",r"C:\Windows"))/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not csc.is_file():raise RuntimeError(".NET Framework C# compiler not available.")
    icon=stage/"neuraflux-logo.ico"
    launcher=temp/"Launcher.cs";setup=temp/"Setup.cs"
    for src,dst in ((SCRIPTS/"Launcher.cs",launcher),(SCRIPTS/"Setup.cs",setup)):
        dst.write_text(src.read_text(encoding="utf-8").replace("0.9.5",version()),encoding="utf-8")
    refs=["/r:System.Windows.Forms.dll","/r:System.IO.Compression.dll","/r:System.IO.Compression.FileSystem.dll"]
    common=[csc,"/nologo","/optimize+","/target:winexe","/platform:x64",f"/win32icon:{icon}",*refs]
    run(*common,f"/out:{stage/'Neuraflux.exe'}",launcher)
    run(*common,f"/out:{stage/'Uninstall.exe'}",setup)
    # Ordinary Windows Setup embeds only sources, icon, launcher and notices.
    # CPython and NumPy (including their Microsoft DLLs) are downloaded by each
    # recipient directly from upstream and are never included in our EXE.
    # An explicit candidate build can stage the three verified CPU libraries only.
    if ggml_cpu_archive is not None:stage_ggml_cpu(stage,ggml_cpu_archive)
    verify_windows_binaries(stage,approved_cpu=ggml_cpu_archive is not None)
    payload=temp/"payload.zip";zip_payload(stage,payload)
    dest=output/f"Neuraflux-{version()}-windows-x64-Setup.exe"
    if dest.exists():raise FileExistsError(dest)
    run(*common,f"/resource:{payload},payload.zip",f"/out:{dest}",setup)
    return [dest]


def linux_dependencies(stage):
    # Derive native package ownership for the exact build image. No guessing
    # Debian package names from the Python version.
    env=dict(os.environ,LD_LIBRARY_PATH=str(stage/"runtime/lib"))
    known=set()
    package_re=re.compile(r"^[a-z0-9][a-z0-9+.-]*(?::[a-z0-9][a-z0-9-]*)?$")
    verified=set()

    def owner_for(path):
        path=str(path)
        if Path(path).resolve().is_relative_to(stage.resolve()):return set()
        for candidate in (path,str(Path(path).resolve()),path.replace("/usr/lib/","/lib/",1),path.replace("/lib/","/usr/lib/",1)):
            query=subprocess.run(["dpkg-query","-S",candidate],capture_output=True,text=True)
            if query.returncode:continue
            found=set()
            for row in query.stdout.splitlines():
                fields=row.split(": ",1)
                if len(fields)!=2 or not fields[1].startswith("/"):continue
                if fields[1]!=candidate and Path(fields[1]).resolve()!=Path(path).resolve():continue
                proposed=fields[0].split(", ")
                for owner in proposed:
                    if not package_re.fullmatch(owner):continue
                    if owner not in verified:
                        status=subprocess.run(["dpkg-query","-W","-f=${db:Status-Abbrev}",owner],capture_output=True,text=True)
                        if status.returncode or not status.stdout.startswith("ii"):continue
                        verified.add(owner)
                    found.add(owner.split(":")[0])
            if found:return found
        raise RuntimeError(f"No installed Debian package owns {path}")

    files=[stage/"runtime/bin/python3.15"]
    files.extend(p for p in (stage/"runtime/lib").rglob("*") if p.is_file() and (".so" in p.name))
    for file in files:
        result=subprocess.run(["ldd",str(file)],capture_output=True,text=True,env=env)
        if "not found" in result.stdout:raise RuntimeError(f"Unresolved native dependency for {file.name}: {result.stdout}")
        for line in result.stdout.splitlines():
            tokens=line.strip().split()
            path=next((x for x in tokens if x.startswith("/")),None)
            if path is not None:known.update(owner_for(path))
    # ldd sees shared libraries only. Tk also needs the Tcl/Tk script runtime.
    # Ask the actual packaged Tk interpreter where its init scripts come from
    # and resolve those precise files to installed distro packages as well.
    runtime=stage/"runtime/bin/python3.15"
    script="import json, tkinter; from pathlib import Path; r=tkinter.Tk(); r.withdraw(); print(json.dumps([str(Path(str(r.tk.call('info','library')))/'init.tcl'),str(Path(str(r.tk.call('set','tk_library')))/'tk.tcl')])); r.destroy()"
    try:
        script_files=json.loads(run(runtime,"-I","-B","-c",script,capture_output=True,text=True,env=env).stdout)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Tcl/Tk initialization probe failed: {exc.stderr}") from exc
    if len(script_files)!=2:raise RuntimeError("Could not establish Tcl/Tk script dependencies.")
    for source in script_files:
        if not Path(source).is_file():raise RuntimeError(f"Missing Tcl/Tk initialization script: {source}")
        known.update(owner_for(source))
    if "libc6" not in known:raise RuntimeError("Could not establish libc dependency.")
    return sorted(known)

def build_deb(stage,output,temp):
    release=Path("/etc/os-release").read_text(encoding="utf-8")
    if 'VERSION_ID="24.04"' not in release or "ID=ubuntu" not in release:
        raise RuntimeError("Debian-format distribution currently targets Ubuntu 24.04 x86_64 only.")
    deps=linux_dependencies(stage)
    deb=temp/"deb";control=deb/"DEBIAN";control.mkdir(parents=True)
    name="neuraflux-"+version()
    root=deb/"opt"/name
    root.parent.mkdir()
    shutil.copytree(stage,root)
    # Package-managed installs are removed by the system package manager.
    (root/"install-neuraflux.sh").unlink()
    (root/"uninstall-neuraflux.sh").unlink()
    (root/"desktop_install.py").unlink()
    apps=deb/"usr/share/applications";apps.mkdir(parents=True)
    (apps/f"{name}.desktop").write_text(f"[Desktop Entry]\nName=Neuraflux {version()}\nComment=Private local AI studio\nExec=/opt/{name}/neuraflux-launch\nIcon=/opt/{name}/neuraflux-logo.png\nTerminal=false\nType=Application\nCategories=Development;Science;\n",encoding="utf-8")
    dep=",".join("libc6 (>= 2.39)" if p=="libc6" else p for p in deps)
    (control/"control").write_text(f"Package: {name}\nVersion: {version()}\nSection: science\nPriority: optional\nArchitecture: amd64\nMaintainer: Neuraflux Project <opensource@neuraflux.invalid>\nDepends: {dep}\nDescription: Neuraflux private local AI studio\n Experimental CPU/RAM/file-backed GGUF execution, bundled Python and NumPy.\n",encoding="utf-8")
    dest=output/f"Neuraflux-{version()}-ubuntu24.04-amd64.deb"
    if dest.exists():raise FileExistsError(dest)
    run("dpkg-deb","--root-owner-group","--build",deb,dest)
    return dest


def build_linux(stage,output,temp):
    for filename in ("neuraflux-launch","install-neuraflux.sh","uninstall-neuraflux.sh"):
        shutil.copy2(SCRIPTS/filename,stage/filename)
        (stage/filename).chmod(0o755)
    shutil.copy2(SCRIPTS/"desktop_install.py",stage/"desktop_install.py")
    (stage/"VERSION").write_text(version()+"\n",encoding="ascii")
    launcher=stage/"neuraflux-launch"
    run(launcher,"--smoke-test")
    dest=output/f"Neuraflux-{version()}-linux-x64.tar.gz"
    if dest.exists():raise FileExistsError(dest)
    with tarfile.open(dest,"x:gz",compresslevel=5) as tar:
        tar.add(stage,arcname=f"Neuraflux-{version()}")
    return [dest,build_deb(stage,output,temp)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--numpy-python",type=Path,default=Path(sys.executable),help="Existing interpreter with tested NumPy")
    parser.add_argument("--ggml-cpu-archive",type=Path,help="Candidate only: exact verified local b13368 archive, no downloads")
    args=parser.parse_args()
    if args.ggml_cpu_archive is not None and sys.platform!="win32":raise ValueError("GGML CPU archive candidate is Windows only")
    args.output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neuraflux-desktop-build-") as work:
        temp=Path(work);stage=temp/"app";stage.mkdir()
        if sys.platform=="win32":
            app_payload(stage,stage/"runtime/Lib/site-packages")
            result=build_windows(stage,args.output,temp,args.ggml_cpu_archive)
        else:
            runtime(stage,args.numpy_python.resolve())
            result=build_linux(stage,args.output,temp)
        for file in result:
            h=hashlib.file_digest(file.open("rb"),"sha256").hexdigest()
            print(f"{h}  {file.name}",flush=True)
            file.with_suffix(file.suffix+".sha256").write_text(f"{h}  {file.name}\n",encoding="ascii")

if __name__=="__main__":main()
