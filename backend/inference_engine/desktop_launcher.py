"""Native desktop launcher entry point, plus loopback engine helpers."""
import http.client
import json
from pathlib import Path
import re
import socket
import sys


def engine_entry():
    executable = Path(sys.executable)
    if sys.platform == "win32" and executable.name.lower() == "pythonw.exe" and executable.with_name("python.exe").is_file():
        executable = executable.with_name("python.exe")
    if Path(sys.argv[0]).suffix.lower() == ".pyz":
        return [str(executable), str(Path(sys.argv[0]).resolve())]
    return [str(executable), "-m", "inference_engine.standalone"]


def launch_command(model, sha, context, ram, gpu=0, nvrtc="", *, backend="hybrid", port=8765, deadline_s=120):
    path = Path(model).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("Please select a regular .gguf file.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        raise ValueError("Enter or calculate a 64-digit SHA-256.")
    from .standalone import parser, validate_options
    flags = ["serve", "--gui", "--model", str(path), "--sha256", sha.lower(),
             "--context", str(context), "--ram-mib", str(ram), "--port", str(port),
             "--backend", backend, "--gpu-mib", str(gpu), "--deadline-s", str(deadline_s)]
    if nvrtc:
        flags.extend(["--nvrtc", nvrtc])
    validate_options(parser().parse_args(flags))
    return engine_entry()+flags


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def local_api(port, token, path, payload=None, *, timeout=10):
    """Direct loopback only; ignores system proxies and never follows redirects."""
    if path not in ("/health","/gui/status","/v1/generate","/v1/generate-text","/v1/models","/v1/chat/completions"):
        raise ValueError("unsupported local API route")
    headers={"Authorization":f"Bearer {token}"}
    body=None
    if payload is not None:
        body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode("utf-8")
        headers["Content-Type"]="application/json"
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        conn.request("GET" if body is None else "POST",path,headers=headers,body=body)
        response=conn.getresponse();raw=response.read(2*1024*1024+1)
        if len(raw)>2*1024*1024:raise RuntimeError("Local response too large.")
        data=json.loads(raw)
        if response.status!=200:
            error=data.get("error",data.get("status","request refused")) if isinstance(data,dict) else "invalid response"
            if isinstance(error,dict):error=error.get("message","request refused")
            raise RuntimeError(f"HTTP {response.status}: {error}")
        if not isinstance(data,dict):raise RuntimeError("Invalid local response.")
        return data
    finally:conn.close()


def engine_ready(port, token):
    try:
        return local_api(port,token,"/health",timeout=1).get("status")=="ready"
    except (OSError,ValueError,RuntimeError,http.client.HTTPException):
        return False


def main():
    if sys.version_info < (3,15):
        print("Neuraflux requires Python 3.15 or newer.",file=sys.stderr)
        return 2
    try:
        import tkinter as tk
        from .native_studio import NativeStudio
        root=tk.Tk()
    except Exception as exc:
        print(f"Desktop studio unavailable: {exc}. Install the Tk binding for your Python and use a graphical desktop, or use serve --gui.",file=sys.stderr)
        return 2
    NativeStudio(root)
    root.mainloop()
    return 0


if __name__=="__main__":raise SystemExit(main())
