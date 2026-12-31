"""Optional bounded real-model native acceptance (existing GGUF, no downloads)."""
import argparse,json,sys,time,tkinter as tk
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from inference_engine.native_studio import NativeStudio,MODES
from inference_engine.desktop_launcher import local_api

p=argparse.ArgumentParser(description=__doc__);p.add_argument("model");p.add_argument("sha256");p.add_argument("--cpu-only",action="store_true",help="force CPU for bounded acceptance");args=p.parse_args()
root=tk.Tk();root.withdraw();ui=NativeStudio(root);error=[];receipt=[];start=time.perf_counter()

def finish(exc=None):
    if exc:error.append(str(exc))
    ui.stop();ui.dispose()
def response():
    try:
        if ui.busy:root.after(100,response);return
        assert ui.turns[-1]["role"]=="assistant",ui.notice.get()
        assert 1<=int(ui.metrics["count"].get())<=2
        receipt.append({"model_sha256":ui.info["model_sha256"],"backend":ui.info["backend"],"profile_note":ui.profile.note,"context":ui.info["context"],"ram_budget_mib":ui.info["ram_budget_mib"],"gpu_budget_mib":ui.info["gpu_budget_mib"],"completion_tokens":int(ui.metrics["count"].get()),"gpu_peak_payload_mib_display":ui.metrics["gpu"].get(),"tokens_per_s_display":ui.metrics["rate"].get(),"total_wall_s":time.perf_counter()-start,"native_no_browser":True,"scope":"bounded real model UI/API technical acceptance; not quality or benchmark"});finish()
    except Exception as exc:finish(exc)
def ready():
    try:
        if ui.info is None:
            if not ui.preparing and not ui.loading:raise RuntimeError(ui.notice.get())
            root.after(100,ready);return
        assert ui.info["model_sha256"]==args.sha256 and not ui.advanced_open and not ui.options_open
        assert local_api(ui.port,ui.token,"/health")["status"]=="ready"
        ui.mode.set(MODES[1]);ui.max_tokens.set("2");ui.prompt.insert("1.0","Hello");ui.send_button.invoke();root.after(100,response)
    except Exception as exc:finish(exc)
with (patch("inference_engine.auto_profile.probe_gpu",return_value=(0,"CPU-only bounded acceptance")) if args.cpu_only else nullcontext()),patch("tkinter.filedialog.askopenfilename",return_value=args.model),patch("webbrowser.open_new_tab",side_effect=AssertionError("browser must not open")):
    ui.sha.set(args.sha256);ui.select_button.invoke();root.after(100,ready);root.after(75000,lambda:finish(RuntimeError("bounded real test exceeded 75 seconds")) if not receipt else None);root.mainloop()
if error:print(json.dumps({"status":"failed","error":error}));raise SystemExit(1)
print(json.dumps({"status":"passed",**receipt[0]},indent=2))
