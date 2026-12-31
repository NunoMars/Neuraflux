"""One-time, opt-in user-space install from this checkout; no administrator or PATH changes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import venv

ROOT=Path(__file__).resolve().parents[1]
PREFIX=ROOT/".venv-neuraflux"


def expected_version(root=ROOT):
    with (root/"pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def isolated_env():
    env=os.environ.copy()
    for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV"):
        env.pop(key,None)
    return env


def venv_python(prefix):
    return prefix/("Scripts/python.exe" if sys.platform=="win32" else "bin/python")


def ensure_install(root=ROOT,prefix=PREFIX):
    if sys.version_info[:2]<(3,15):raise RuntimeError("Python 3.15 or newer is required. Install it first; no download is performed here.")
    # Never follow a pre-existing symlink/junction into another installation.
    if prefix.is_symlink() or prefix.resolve()!=prefix.absolute():raise RuntimeError("Dedicated environment path must be a regular directory in this checkout.")
    executable=venv_python(prefix)
    if prefix.exists():
        if not (prefix/"pyvenv.cfg").is_file() or not executable.is_file():raise RuntimeError(f"Existing {prefix.name} is not a complete virtual environment. Move it aside manually and retry.")
    else:
        print(f"Creating private Python environment: {prefix.name}",flush=True)
        venv.EnvBuilder(with_pip=True,clear=False).create(prefix)
    env=isolated_env()
    code="import sys; sys.exit(int(sys.version_info[:2]<(3,15)))"
    subprocess.run([str(executable),"-c",code],check=True,env=env)
    if subprocess.run([str(executable),"-c","import tkinter"],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
        raise RuntimeError("The matching Python Tk binding is missing. Install it for your Python 3.15 interpreter and retry.")
    version=expected_version(root)
    check="import sys; import importlib.metadata as m; import numpy; import tkinter; sys.exit(int(m.version('neuraflux')!=sys.argv[1]))"
    installed=subprocess.run([str(executable),"-c",check,version],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    if not installed:
        print(f"Installing Neuraflux {version} in the private environment. Python packages may be downloaded from your configured package index; no model is downloaded.",flush=True)
        subprocess.run([str(executable),"-m","pip","install","--disable-pip-version-check","--no-input",str(root)],check=True,env=env)
    subprocess.run([str(executable),"-m","pip","check"],check=True,env=env)
    try:
        subprocess.run([str(executable),"-c",check,version],check=True,env=env)
    except subprocess.CalledProcessError as e:
        raise RuntimeError("The matching Python Tk binding or package is missing. Install the Tk binding for your Python 3.15 interpreter and retry.") from e
    return executable,env


def desktop_entry(executable, destination):
    if not sys.platform.startswith("linux"):raise ValueError("Desktop menu registration is supported by this helper on Linux only.")
    launcher=executable.parent/"neuraflux-gui"
    if not launcher.is_file():raise RuntimeError("Installed GUI command missing.")
    # Desktop Entry spec: escape percent field codes, shell-sensitive chars and quotes.
    target=str(launcher.absolute()).replace("%","%%").replace("\\","\\\\").replace('"','\\"').replace('`','\\`').replace('$','\\$')
    body='[Desktop Entry]\nName=Neuraflux Local Studio\nComment=Start a verified local GGUF language model\nExec="'+target+'"\nTerminal=false\nType=Application\nCategories=Development;Science;\n'
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if destination.is_symlink() or destination.read_text(encoding="utf-8")!=body:raise RuntimeError(f"Desktop entry already exists with different content: {destination}. Remove or rename it manually first.")
    else:
        with destination.open("x",encoding="utf-8",newline="\n") as f:f.write(body)
    print(f"Application menu shortcut: {destination}",flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--install-desktop",action="store_true",help="add a Linux application menu entry explicitly");p.add_argument("--install-only",action="store_true",help="install and report without opening the GUI")
    args=p.parse_args(argv)
    try:
        if args.install_desktop and not sys.platform.startswith("linux"):raise ValueError("Desktop menu registration is Linux-only; on Windows, create a shortcut to this checkout's launch-neuraflux.cmd.")
        executable,env=ensure_install()
        if args.install_desktop:
            data=Path(os.environ.get("XDG_DATA_HOME",str(Path.home()/".local/share")))
            desktop_entry(executable,data/"applications/neuraflux-local-studio.desktop")
        if args.install_only:return 0
        return subprocess.run([str(executable),"-m","inference_engine.desktop_launcher"],env=env).returncode
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
        print(f"Neuraflux setup could not finish: {exc}",file=sys.stderr);return 2


if __name__=="__main__":raise SystemExit(main())
