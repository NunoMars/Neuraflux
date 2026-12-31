"""Optional, local Windows/Linux launcher. No installation of models or drivers."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import webbrowser


def engine_entry():
    executable = Path(sys.executable)
    if sys.platform == "win32" and executable.name.lower() == "pythonw.exe" and executable.with_name("python.exe").is_file():
        executable = executable.with_name("python.exe")
    if Path(sys.argv[0]).suffix.lower() == ".pyz":
        return [str(executable), str(Path(sys.argv[0]).resolve())]
    return [str(executable), "-m", "inference_engine.standalone"]


def launch_command(model, sha, context, ram, gpu=0, nvrtc="", *, backend="hybrid", port=8765):
    path = Path(model).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("Please select a regular .gguf file.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        raise ValueError("Enter or calculate a 64-digit SHA-256.")
    from .standalone import parser, validate_options
    flags = ["serve", "--gui", "--model", str(path), "--sha256", sha.lower(),
             "--context", str(context), "--ram-mib", str(ram), "--port", str(port),
             "--backend", backend, "--gpu-mib", str(gpu)]
    if nvrtc:
        flags.extend(["--nvrtc", nvrtc])
    validate_options(parser().parse_args(flags))
    return engine_entry()+flags


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def engine_ready(port, token):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/health", headers={"Authorization":f"Bearer {token}"})
        response=conn.getresponse()
        return response.status==200 and json.loads(response.read(4096)).get("status")=="ready"
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def main():
    if sys.version_info < (3, 15):
        print("Neuraflux requires Python 3.15 or newer.", file=sys.stderr)
        return 2
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        root=tk.Tk()
    except (ImportError, RuntimeError) as exc:
        print(f"Desktop launcher unavailable: {exc}. Install the Tk binding for your Python or use serve --gui.",file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Cannot open desktop launcher: {exc}. Run on a graphical desktop or use serve --gui.",file=sys.stderr)
        return 2
    root.title("Neuraflux · Start Local Studio")
    root.geometry("690x650")
    root.minsize(560,550)
    frame=ttk.Frame(root,padding=18);frame.pack(fill="both",expand=True);frame.columnconfigure(1,weight=1)
    model=tk.StringVar();sha=tk.StringVar();context=tk.StringVar(value="128");ram=tk.StringVar(value="2048");gpu=tk.StringVar(value="0");nvrtc=tk.StringVar();backend=tk.StringVar(value="hybrid");status=tk.StringVar(value="Select a local model. No files are uploaded.")
    messages=queue.Queue();proc=None;token=None;url=None;starting=False;hashing=False;ready=False
    def choose_model():
        filename=filedialog.askopenfilename(title="Choose model",filetypes=[("GGUF language model","*.gguf"),("All files","*")]);
        if filename:model.set(filename);sha.set("")
    def choose_nvrtc():
        filename=filedialog.askopenfilename(title="Choose NVRTC DLL",filetypes=[("Windows DLL","*.dll"),("All files","*")]);
        if filename:nvrtc.set(filename)
    title=ttk.Label(frame,text="Neuraflux Local Studio",font=("TkDefaultFont",20,"bold"));title.grid(row=0,column=0,columnspan=3,sticky="w",pady=(0,8))
    ttk.Label(frame,text="Run a verified local model in your browser. This launcher starts the engine on this computer only.",wraplength=620).grid(row=1,column=0,columnspan=3,sticky="w",pady=(0,16))
    ttk.Label(frame,text="Model GGUF").grid(row=2,column=0,sticky="w",pady=6); model_entry=ttk.Entry(frame,textvariable=model);model_entry.grid(row=2,column=1,sticky="ew",padx=8);model_btn=ttk.Button(frame,text="Browse…",command=choose_model);model_btn.grid(row=2,column=2)
    ttk.Label(frame,text="Expected SHA-256").grid(row=3,column=0,sticky="w",pady=6);sha_entry=ttk.Entry(frame,textvariable=sha);sha_entry.grid(row=3,column=1,sticky="ew",padx=8)
    def calculate():
        nonlocal hashing
        try:
            path=Path(model.get()).resolve(strict=True)
            if not path.is_file() or path.suffix.lower()!=".gguf":raise ValueError("Select a GGUF first.")
        except (OSError,ValueError) as exc:messagebox.showerror("Model",str(exc));return
        hashing=True;status.set("Calculating local SHA-256 (this may take time)…");update_buttons()
        def worker():
            try:
                with path.open("rb") as f: value=hashlib.file_digest(f,"sha256").hexdigest()
                messages.put(("sha",str(path),value))
            except OSError as exc:messages.put(("hash_error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()
    hash_btn=ttk.Button(frame,text="Calculate",command=calculate);hash_btn.grid(row=3,column=2)
    ttk.Label(frame,text="Prefer the model publisher's checksum. Calculate only pins the local file; it does not verify its provenance.",wraplength=620).grid(row=4,column=0,columnspan=3,sticky="w",pady=(0,12))
    ttk.Label(frame,text="Context tokens").grid(row=5,column=0,sticky="w",pady=5);context_entry=ttk.Entry(frame,textvariable=context);context_entry.grid(row=5,column=1,sticky="ew",padx=8)
    ttk.Label(frame,text="RAM budget (MiB)").grid(row=6,column=0,sticky="w",pady=5);ram_entry=ttk.Entry(frame,textvariable=ram);ram_entry.grid(row=6,column=1,sticky="ew",padx=8)
    ttk.Label(frame,text="Backend").grid(row=7,column=0,sticky="w",pady=5); backend_box=ttk.Combobox(frame,textvariable=backend,values=("hybrid","resident","graph","native-half","aligned-q4","token-graph","bundle-graph") if sys.platform=="win32" else ("hybrid",),state="readonly");backend_box.grid(row=7,column=1,sticky="ew",padx=8)
    ttk.Label(frame,text="GPU budget (MiB)").grid(row=8,column=0,sticky="w",pady=5);gpu_entry=ttk.Entry(frame,textvariable=gpu);gpu_entry.grid(row=8,column=1,sticky="ew",padx=8)
    ttk.Label(frame,text="CUDA NVRTC DLL").grid(row=9,column=0,sticky="w",pady=5);nvrtc_entry=ttk.Entry(frame,textvariable=nvrtc);nvrtc_entry.grid(row=9,column=1,sticky="ew",padx=8);nvrtc_btn=ttk.Button(frame,text="Browse…",command=choose_nvrtc);nvrtc_btn.grid(row=9,column=2)
    ttk.Label(frame,text="CPU-only works on supported Windows/Linux. Positive GPU budget requires Windows, NVIDIA and an explicit compatible NVRTC DLL. Adjust budgets for your hardware; reserve remains at least 4096 MiB.",wraplength=620).grid(row=10,column=0,columnspan=3,sticky="w",pady=(3,14))
    def start():
        nonlocal proc,token,url,starting,ready
        try:
            port=free_port();cmd=launch_command(model.get(),sha.get().strip(),int(context.get()),int(ram.get()),int(gpu.get()),nvrtc.get().strip(),backend=backend.get(),port=port)
            token=secrets.token_urlsafe(32);url=f"http://127.0.0.1:{port}/gui/";env=dict(os.environ,NEURAFLUX_API_TOKEN=token)
            flags=getattr(subprocess,"CREATE_NO_WINDOW",0) if sys.platform=="win32" else 0
            proc=subprocess.Popen(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,encoding="utf-8",errors="replace",creationflags=flags)
        except (OSError,ValueError,RuntimeError) as exc:
            token=None;url=None;messagebox.showerror("Unable to start engine",str(exc));return
        starting=True;ready=False;status.set("Verifying model and loading engine. Large files may take minutes…");update_buttons()
        child=proc
        def read():
            with child.stderr as stream:
                for line in stream:
                    messages.put(("log",line.strip()))
        def wait_ready():
            while child.poll() is None:
                if engine_ready(port,env["NEURAFLUX_API_TOKEN"]):messages.put(("ready",child));return
                time.sleep(.5)
        threading.Thread(target=read,daemon=True).start();threading.Thread(target=wait_ready,daemon=True).start()
    def stop():
        nonlocal starting,ready,token,url
        if proc is not None and proc.poll() is None:
            proc.terminate();status.set("Stopping engine…")
        starting=True;ready=False;token=None;url=None;update_buttons()
    def copy_token():
        if token:
            root.clipboard_clear();root.clipboard_append(token);status.set("Token copied. Paste into the browser connection form; clear your clipboard when finished.")
    def open_browser():
        if ready and url:
            try:
                if not webbrowser.open_new_tab(url):status.set(f"Open {url} in your browser and copy the token.")
            except webbrowser.Error:
                status.set(f"Open {url} in your browser and copy the token.")
    start_btn=ttk.Button(frame,text="Start local studio",command=start);start_btn.grid(row=11,column=0,sticky="ew",pady=5);stop_btn=ttk.Button(frame,text="Stop engine",command=stop);stop_btn.grid(row=11,column=1,sticky="w",padx=8)
    copy_btn=ttk.Button(frame,text="Copy access token",command=copy_token);copy_btn.grid(row=12,column=0,sticky="ew",pady=5);open_btn=ttk.Button(frame,text="Open browser",command=open_browser);open_btn.grid(row=12,column=1,sticky="w",padx=8)
    ttk.Label(frame,textvariable=status,wraplength=620,foreground="#245f55").grid(row=13,column=0,columnspan=3,sticky="w",pady=10)
    log=ttk.Label(frame,text="",wraplength=620);log.grid(row=14,column=0,columnspan=3,sticky="w")
    fields=(model_entry,model_btn,sha_entry,hash_btn,context_entry,ram_entry,gpu_entry,nvrtc_entry,nvrtc_btn)
    def update_buttons():
        running=proc is not None and proc.poll() is None
        blocked=running or hashing
        for w in fields:w.configure(state="disabled" if blocked else "normal")
        if sys.platform!="win32":
            gpu_entry.configure(state="disabled");nvrtc_entry.configure(state="disabled");nvrtc_btn.configure(state="disabled")
        backend_box.configure(state="disabled" if blocked else "readonly")
        start_btn.configure(state="disabled" if blocked else "normal");stop_btn.configure(state="normal" if running else "disabled")
        copy_btn.configure(state="normal" if ready and token else "disabled");open_btn.configure(state="normal" if ready and url else "disabled")
    def poll():
        nonlocal hashing,starting,ready,token,url,proc
        try:
            while True:
                item=messages.get_nowait()
                if item[0]=="sha":
                    hashing=False;sha.set(item[2]);status.set("Local hash calculated. Compare it with the publisher checksum where available.")
                elif item[0]=="hash_error":hashing=False;status.set(item[1])
                elif item[0]=="log":log.configure(text=item[1])
                elif item[0]=="ready" and proc is item[1] and proc.poll() is None and token:
                    starting=False;ready=True;status.set("Engine ready. Copy the access token and paste it into the browser.");open_browser()
        except queue.Empty:pass
        if proc is not None and proc.poll() is not None:
            code=proc.returncode;proc=None;token=None;url=None;starting=False;ready=False;status.set(f"Engine exited (code {code}). Select a model and start again.")
        update_buttons();root.after(200,poll)
    def close():
        if proc is not None and proc.poll() is None:
            if not messagebox.askyesno("Stop engine?","Closing will stop your local Neuraflux engine."):return
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close);update_buttons();root.after(200,poll);root.mainloop();return 0


if __name__=="__main__":
    raise SystemExit(main())
