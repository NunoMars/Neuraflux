"""Native desktop launcher entry point, plus loopback engine helpers."""
import hashlib
import http.client
import math
import hmac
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


def adapter_selection(manifest, base_sha, ram_mib):
    path=Path(manifest)
    if path.name!="manifest.json" or path.is_symlink() or path.stat().st_size>1024*1024:
        raise ValueError("Select an exported Neuraflux adapter manifest.json (max 1 MiB).")
    raw=path.read_bytes()
    if len(raw)>1024*1024:raise ValueError("Adapter manifest too large")
    doc=json.loads(raw)
    if doc.get("base_sha256")!=base_sha or doc.get("layout")!="direct_gguf_rows" or doc.get("schema") not in (1,2):
        raise ValueError("Adapter does not match the selected GGUF.")
    targets=doc.get("targets")
    if not isinstance(targets,dict) or not targets:raise ValueError("Adapter targets missing")
    size=0
    for target in targets.values():
        for key in ("A","B","G"):
            if key not in target:continue
            n=target[key].get("bytes")
            if type(n) is not int or n<1:raise ValueError("Invalid adapter tensor size")
            size+=n
    cap=max(8,math.ceil(size/(1024**2))+4)
    if cap>=ram_mib:raise MemoryError("Adapter does not fit the admitted RAM budget.")
    return (str(path.parent.resolve()),hashlib.sha256(raw).hexdigest(),cap)


def launch_command(model, sha, context, ram, gpu=0, nvrtc="", *, backend="hybrid", port=8765, deadline_s=120, desktop_private=False, pins=None, adapter=None, prefill_block=4, verified_stream_lookup=False, adaptive_stream_lookup=False, retain_generated_prefix=False, fused_q8=False, native_draft=None, native_cpu_runtime=None, dual_nvme=None, yi34b_config=None,compact13_config=None):
    path = Path(model).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("Please select a regular .gguf file.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        raise ValueError("Enter or calculate a 64-digit SHA-256.")
    from .standalone import parser, validate_options
    flags = ["serve", "--gui", "--model", str(path), "--sha256", sha.lower(),
             "--context", str(context), "--ram-mib", str(ram), "--port", str(port),
             "--backend", backend, "--gpu-mib", str(gpu), "--deadline-s", str(deadline_s)]
    if adapter is not None:
        if backend!="hybrid":raise ValueError("Studio adapter supports hybrid backend only")
        directory,digest,cap=adapter
        flags.extend(["--adapter-dir",directory,"--adapter-sha",digest,"--adapter-ram-mib",str(cap)])
    if yi34b_config is not None:
        if not desktop_private or backend!="hybrid" or prefill_block!=16 or not (verified_stream_lookup and adaptive_stream_lookup and retain_generated_prefix and pins) or (adapter and (adapter[1]!="396ed52cf1b8b3af5a061b3f742c5020a6b256ebe802458fcfc4b8667d62d711" or adapter[2]!=64)) or dual_nvme or native_draft or native_cpu_runtime or fused_q8:raise ValueError("explicit Yi34B Studio route required")
        flags.extend(["--yi34b-config",str(yi34b_config),"--tail-prefill-head"])
    if compact13_config is not None:
        if not desktop_private or backend!="hybrid" or prefill_block!=8 or not (verified_stream_lookup and adaptive_stream_lookup and retain_generated_prefix and pins) or adapter or dual_nvme or native_draft or native_cpu_runtime or fused_q8 or yi34b_config:raise ValueError("explicit compact 13B Studio route required")
        flags.extend(["--compact13-config",str(compact13_config),"--tail-prefill-head"])
    if dual_nvme is not None:
        if not desktop_private or backend!="hybrid" or not fused_q8 or not retain_generated_prefix or not pins or native_cpu_runtime or native_draft or adapter or verified_stream_lookup or adaptive_stream_lookup:
            raise ValueError("13B dual route requires private exact retained-prefix hybrid")
    if fused_q8 and (not desktop_private or backend!="hybrid" or not gpu or adapter is not None or prefill_block!=8 or (dual_nvme is None and path.stat().st_size>(gpu+ram)*1024**2)):
        raise ValueError("fused Q8 Studio requires admitted eight-row RAM/GPU hybrid without adapter")
    if desktop_private:
        if port!=0:raise ValueError("desktop engine must bind its own port")
        flags.append("--desktop-ready")
        if backend=="hybrid":
            flags.extend(["--batch-prefill","--prefill-block",str(prefill_block)])
            if native_cpu_runtime is None:flags.append("--prefix-cache")
            else:
                if not fused_q8 or verified_stream_lookup or adaptive_stream_lookup or retain_generated_prefix or native_draft is not None:
                    raise ValueError("native CPU route cannot use exact speculative or prefix reuse options")
                flags.extend(["--native-cpu-q8",str(native_cpu_runtime)])
            if fused_q8:flags.append("--q8-batch")
            if dual_nvme is not None:
                pack,index,runtime=dual_nvme
                flags.extend(["--dual-nvme-pack",pack,"--dual-nvme-index-sha",index,"--dual-nvme-cpu-runtime",runtime,"--tail-prefill-head"])
            if retain_generated_prefix:flags.append("--retain-generated-prefix")
            if verified_stream_lookup:flags.append("--verified-stream-lookup")
            if adaptive_stream_lookup:flags.append("--adaptive-stream-lookup")
            if gpu and path.stat().st_size>gpu*1024**2:
                flags.append("--stream-gpu")
                if sys.platform=="win32" and path.stat().st_size>(gpu+ram)*1024**2:
                    flags.extend(["--direct","--prefetch"])
                    if yi34b_config is None and dual_nvme is None and path.stat().st_size>=16*1024**3 and pins and adapter is None:flags.append("--prefer-pinned-io")
        elif backend=="bundle-graph" and retain_generated_prefix:
            flags.extend(["--prefix-cache","--retain-generated-prefix"])
    if native_draft is not None:
        if not fused_q8:raise ValueError("native draft requires fused Q8 Studio")
        flags.extend(["--native-draft-model",str(native_draft[0]),"--native-draft-sha",native_draft[1]])
    if nvrtc:
        flags.extend(["--nvrtc", nvrtc])
        if pins:flags.extend(["--nvrtc-sha256",pins[0],"--nvrtc-builtins-sha256",pins[1]])
    validate_options(parser().parse_args(flags))
    return engine_entry()+flags


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LocalAPIError(RuntimeError):
    def __init__(self,status,message):
        self.status=status
        super().__init__(f"HTTP {status}: {message}")


def parse_ready(line,pid,sha):
    # Windows venv redirector may be the Popen PID rather than real CPython.
    # The frame comes only from the inherited child stdout pipe; HMAC proves HTTP identity.
    event=json.loads(line)
    if not isinstance(event,dict) or set(event)!={"event","pid","port","model_sha256"} or event["event"]!="ready" or type(event["pid"]) is not int or event["pid"]<1 or event["model_sha256"]!=sha or type(event["port"]) is not int or not 1024<=event["port"]<=65535:raise RuntimeError("Invalid child readiness frame")
    return event["port"]


def local_api(port, token, path, payload=None, *, timeout=10, private=False):
    """Direct loopback only; ignores system proxies and never follows redirects."""
    if path not in ("/health","/gui/status","/v1/generate","/v1/generate-text","/v1/models","/v1/chat/completions","/v1/history"):
        raise ValueError("unsupported local API route")
    headers={"Authorization":f"Bearer {token}"}
    body=None
    if payload is not None:
        body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode("utf-8")
        headers["Content-Type"]="application/json"
    if private:
        from .local_auth import request_header,response_proof,RESPONSE_HEADER
        headers["Authorization"],nonce=request_header(token,"GET" if body is None else "POST",path,body or b"")
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        conn.request("GET" if body is None else "POST",path,headers=headers,body=body)
        response=conn.getresponse();raw=response.read(2*1024*1024+1)
        if len(raw)>2*1024*1024:raise RuntimeError("Local response too large.")
        if private:
            proof=response.getheader(RESPONSE_HEADER,"")
            if not hmac.compare_digest(proof,response_proof(token,nonce,response.status,raw)):raise RuntimeError("Local engine response identity could not be verified")
        data=json.loads(raw)
        if response.status!=200:
            error=data.get("error",data.get("status","request refused")) if isinstance(data,dict) else "invalid response"
            if isinstance(error,dict):error=error.get("message","request refused")
            raise LocalAPIError(response.status,error)
        if not isinstance(data,dict):raise RuntimeError("Invalid local response.")
        return data
    finally:conn.close()


def local_stream(port,token,route,payload,on_progress,*,timeout=120):
    """Authenticated, sequenced private desktop snapshots; no public SSE exposure."""
    from .local_auth import request_header,response_proof,stream_frame_proof,RESPONSE_HEADER
    path="/desktop/stream"
    body=json.dumps({"route":route,"payload":payload},ensure_ascii=False,allow_nan=False).encode("utf-8")
    authorization,nonce=request_header(token,"POST",path,body)
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        conn.request("POST",path,body=body,headers={"Authorization":authorization,"Content-Type":"application/json"})
        response=conn.getresponse()
        if response.status!=200:
            raw=response.read(2*1024*1024+1)
            if len(raw)>2*1024*1024 or not hmac.compare_digest(response.getheader(RESPONSE_HEADER,""),response_proof(token,nonce,response.status,raw)):
                raise RuntimeError("Local stream response identity could not be verified")
            raise LocalAPIError(response.status,"desktop stream refused")
        if response.getheader("Content-Type")!="application/x-ndjson":raise RuntimeError("Invalid local stream format")
        seq=0;total=0;count=0
        while seq<130:
            raw=response.readline(2*1024*1024+1);total+=len(raw)
            if not raw or len(raw)>2*1024*1024 or total>16*1024*1024 or not raw.endswith(b"\n"):raise RuntimeError("Incomplete or oversized desktop stream")
            packet=json.loads(raw)
            if not isinstance(packet,dict) or set(packet)!={"seq","frame","proof"} or type(packet["seq"]) is not int or packet["seq"]!=seq or not isinstance(packet["proof"],str):raise RuntimeError("Invalid desktop stream sequence")
            frame=packet["frame"]
            if not isinstance(frame,dict) or not hmac.compare_digest(packet["proof"],stream_frame_proof(token,nonce,seq,frame)):raise RuntimeError("Local stream frame identity could not be verified")
            seq+=1
            if frame.get("kind")=="token":
                if set(frame)!={"kind","count","text"} or type(frame["count"]) is not int or frame["count"]!=count+1 or frame["count"]>128 or not isinstance(frame["text"],str):raise RuntimeError("Invalid desktop stream token")
                count=frame["count"];on_progress(count,frame["text"])
            elif frame.get("kind")=="final" and set(frame)=={"kind","result"} and isinstance(frame["result"],dict):
                result=frame["result"];meta=result.get("neuraflux",result);tokens=meta.get("tokens")
                if not isinstance(tokens,list) or len(tokens)!=count or not count:raise RuntimeError("Desktop stream final count mismatch")
                return result
            elif frame.get("kind")=="error" and set(frame)=={"kind","status","message"}:
                if frame["status"] not in (400,408,503):raise RuntimeError("Invalid stream error")
                raise LocalAPIError(frame["status"],str(frame["message"]))
            else:raise RuntimeError("Invalid desktop stream frame")
        raise RuntimeError("Desktop stream did not complete")
    finally:conn.close()


def engine_ready(port, token, *, private=False):
    try:
        return local_api(port,token,"/health",timeout=1,private=private).get("status")=="ready"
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
