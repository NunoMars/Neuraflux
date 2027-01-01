"""CPU-only GUI, origin/bearer, packaging and launcher contract tests."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from .desktop_launcher import engine_ready, free_port, launch_command
from .standalone import MIB, available_ram
from .test_standalone import BACKEND, ROOT, make_gguf

TOKEN="test-token_123456789012345678901234567890"

class GuiTest(unittest.TestCase):
    def setUp(self):
        if available_ram()<4352*MIB:self.skipTest("physical host reserve unavailable")
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.model=Path(self.tmp.name)/"synthetic-text.gguf"
        self.sha=make_gguf(self.model,text_vocab=True)
        self.port=free_port();self.origin=f"http://127.0.0.1:{self.port}"
        self.proc=None

    def start(self,*,gui=True,entry=None):
        cmd=(entry or [sys.executable,"-m","inference_engine.standalone"])+["serve","--model",str(self.model),"--sha256",self.sha,"--context","16","--ram-mib","8","--port",str(self.port)]
        if gui:cmd.append("--gui")
        env=dict(os.environ,NEURAFLUX_API_TOKEN=TOKEN)
        self.proc=subprocess.Popen(cmd,cwd=BACKEND,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        self.addCleanup(self.stop)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            if self.proc.poll() is not None:self.fail(self.proc.communicate()[1])
            if engine_ready(self.port,TOKEN):return
            time.sleep(.1)
        self.fail("server was not ready")

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc.communicate(timeout=10)
            self.proc=None

    def request(self,path,*,method="GET",token=TOKEN,origin=None,body=None,host=None):
        conn=http.client.HTTPConnection("127.0.0.1",self.port,timeout=10)
        try:
            headers={}
            if token:headers["Authorization"]="Bearer "+token
            if origin is not None:headers["Origin"]=origin
            if host:headers["Host"]=host
            if body is not None:
                headers["Content-Type"]="application/json";body=json.dumps(body).encode()
            conn.request(method,path,body=body,headers=headers)
            r=conn.getresponse();return r.status,dict(r.getheaders()),r.read()
        finally:conn.close()

    def test_gui_security_and_real_generation(self):
        self.start()
        status,headers,html=self.request("/gui/",token=None)
        self.assertEqual(status,200);self.assertIn(b"Local Studio",html)
        self.assertIn("frame-ancestors 'none'",headers["Content-Security-Policy"])
        self.assertEqual(headers["Cache-Control"],"no-store")
        for path,mime in [("/gui/app.js","text/javascript"),("/gui/style.css","text/css")]:
            status,headers,body=self.request(path,token=None)
            self.assertEqual(status,200);self.assertIn(mime,headers["Content-Type"]);self.assertNotIn(TOKEN.encode(),body)
        self.assertEqual(self.request("/gui/",host="evil.invalid",token=None)[0],403)
        self.assertEqual(self.request("/gui/",origin="http://evil.invalid",token=None)[0],403)
        self.assertEqual(self.request("/gui/status",token=None)[0],401)
        self.assertEqual(self.request("/gui/status",origin="http://evil.invalid")[0],403)
        data=json.loads(self.request("/gui/status")[2]);self.assertEqual(data["model"],self.model.name);self.assertEqual(data["model_sha256"],self.sha)
        self.assertIsNone(data["gpu_peak_payload_bytes"]);self.assertGreater(data["host_available_mib"],0)
        body={"text":"Hello","max_new_tokens":2}
        for origin,token,expected in [(None,TOKEN,403),("http://evil.invalid",TOKEN,403),(self.origin,None,401)]:
            self.assertEqual(self.request("/gui/generate-text",method="POST",origin=origin,token=token,body=body)[0],expected)
        self.assertEqual(self.request("/v1/generate-text",method="POST",origin=self.origin,body=body)[0],403)
        self.assertEqual(self.request("/gui/generate-text",method="OPTIONS",origin="http://evil.invalid")[0],405)
        status,headers,raw=self.request("/gui/generate-text",method="POST",origin=self.origin,body=body)
        self.assertEqual(status,200,raw);result=json.loads(raw);self.assertEqual(result["model_sha256"],self.sha);self.assertGreater(len(result["tokens"]),0);self.assertIsInstance(result["text"],str);self.assertIsNone(result["gpu_peak_payload_bytes"])
        self.assertNotIn("Access-Control-Allow-Origin",headers)
        status,_,raw=self.request("/gui/generate",method="POST",origin=self.origin,body={"tokens":[1,2],"max_new_tokens":2});self.assertEqual(status,200,raw)
        # Browser endpoint and original API both use the same engine, without altering outputs.
        original=json.loads(self.request("/v1/generate-text",method="POST",body=body)[2]);self.assertEqual(original["tokens"],result["tokens"]);self.assertEqual(original["logits_sha256"],result["logits_sha256"])
        self.assertEqual(self.request("/gui/generate",method="POST",origin=self.origin,body={"model":"../../etc/passwd","tokens":[1],"max_new_tokens":1})[0],400)

    def test_gui_opt_in_only(self):
        self.start(gui=False)
        self.assertEqual(self.request("/gui/",token=None)[0],401)
        self.assertEqual(self.request("/gui/status")[0],404)
        self.assertEqual(self.request("/gui/generate",method="POST",origin=self.origin,body={"tokens":[1],"max_new_tokens":1})[0],403)

    def test_zipapp_contains_and_serves_assets(self):
        artifact=Path(self.tmp.name)/"neuraflux.pyz"
        out=subprocess.run([sys.executable,str(ROOT/"scripts/build_neuraflux_standalone.py"),str(artifact)],capture_output=True,text=True,timeout=20)
        self.assertEqual(out.returncode,0,out.stderr)
        with ZipFile(artifact) as zip:
            for name in ("gui/index.html","gui/app.js","gui/style.css","gui/neuraflux-logo.png","gui/neuraflux-logo.svg","gui/neuraflux-logo.ico","gui/neuraflux-wordmark.svg","desktop_launcher.py","native_studio.py","auto_profile.py","conversation.py","model_catalog.py","model_catalog_dialog.py","instruction_templates.py","draft_vocab.py","q4_block_cpu.py"):
                self.assertIn("inference_engine/"+name,zip.namelist())
        self.start(entry=[sys.executable,str(artifact)])
        self.assertEqual(self.request("/gui/",token=None)[0],200)
        self.assertEqual(self.request("/gui/app.js",token=None)[0],200)
        self.assertEqual(self.request("/gui/status")[0],200)

    def test_launcher_command_real_engine(self):
        cmd=launch_command(str(self.model),self.sha,16,8,port=self.port)
        self.assertIn("--gui",cmd);self.assertNotIn(TOKEN,cmd)
        with self.assertRaises(ValueError):launch_command(str(self.model),"not a checksum",16,8)
        with self.assertRaises(ValueError):launch_command(str(self.model),self.sha,4097,8)
        env=dict(os.environ,NEURAFLUX_API_TOKEN=TOKEN,PYTHONPATH=str(BACKEND))
        self.proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);self.addCleanup(self.stop)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            if self.proc.poll() is not None:self.fail(self.proc.communicate()[1])
            if engine_ready(self.port,TOKEN):break
            time.sleep(.1)
        else:self.fail("launcher engine not ready")
        self.assertEqual(self.request("/gui/status")[0],200)

    @unittest.skipUnless(sys.platform=="win32","Windows direct disk flags")
    def test_large_desktop_auto_streams_gpu_and_ssd(self):
        from .runtime import Config
        path=Path(self.tmp.name)/"larger-fixture.gguf";sha=make_gguf(path,config=Config(4096,256,1,8,2,4096,32),quant_kind="q8_0")
        self.assertGreater(path.stat().st_size,2*1024**2)
        dll=Path(self.tmp.name)/"nvrtc64_fixture.dll";dll.write_bytes(b"not executed")
        cmd=launch_command(str(path),sha,16,1,1,str(dll),port=0,desktop_private=True)
        for flag in ("--stream-gpu","--direct","--prefetch","--batch-prefill","--prefix-cache"):self.assertIn(flag,cmd)

    def test_desktop_widget_flow_if_display_available(self):
        # Actual native entry point, Tk widgets, CPU model and local HTTP API.
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            from .conversation import MODES,validate_history
            from .desktop_launcher import local_api
            window=tk.Tk();window.withdraw()
        except Exception as exc:self.skipTest(f"Tk graphical display unavailable: {exc}")
        errors=[];completed=[];instances=[];history_path=Path(self.tmp.name)/"history.json";browser=[]
        def construct(root):
            ui=NativeStudio(root);instances.append(ui)
            self.assertEqual(str(ui.prompt.cget("state")),"disabled")
            self.assertIn("Choose a local",ui.model_gate_text.get())
            self.assertFalse(ui.model_panel_open)
            self.assertFalse(ui.spinner_label.grid_info())
            self.assertTrue(ui.light_theme);ui.toggle_theme();self.assertFalse(ui.light_theme);ui.toggle_theme()
            window.after(100,choose)
            return ui
        def fail(exc):
            window.after_cancel(timeout_id)
            errors.append(exc)
            if instances:instances[0].stop();instances[0].dispose()
            else:window.destroy()
        def choose():
            try:
                ui=instances[0];self.assertFalse(ui.advanced_open);self.assertFalse(ui.manual.get());ui.select_button.invoke();window.after(100,wait_ready)
            except BaseException as exc:fail(exc)
        def wait_ready():
            try:
                ui=instances[0]
                if ui.info is None:
                    if not ui.preparing and not ui.loading:raise AssertionError(ui.notice.get())
                    window.after(100,wait_ready);return
                self.assertEqual(ui.info["model_sha256"],self.sha);self.assertEqual(ui.info["context"],32);self.assertEqual(ui.info["gpu_budget_mib"],0)
                self.assertTrue(ui.endpoint.get().startswith("http://127.0.0.1:"));self.assertEqual(str(ui.send_button.cget("state")),"normal");self.assertEqual(str(ui.prompt.cget("state")),"normal");self.assertIn("Ready",ui.model_gate_text.get())
                # Actual independent API client works, invalid bearer fails.
                self.assertEqual(local_api(ui.port,ui.token,"/health")["status"],"ready")
                with self.assertRaisesRegex(RuntimeError,"HTTP 401"):local_api(ui.port,"invalid","/health")
                ui.mode.set(MODES[1]);ui.max_tokens.set("2");ui.prompt.insert("1.0","Hello");ui.send_button.invoke();self.assertTrue(ui.spinner_label.grid_info());self.assertEqual(str(ui.prompt.cget("state")),"disabled");window.after(100,wait_response)
            except BaseException as exc:fail(exc)
        def wait_response():
            try:
                ui=instances[0]
                if ui.busy:window.after(100,wait_response);return
                self.assertFalse(ui.spinner_label.grid_info());self.assertEqual(str(ui.prompt.cget("state")),"normal")
                self.assertEqual(ui.turns[-1]["role"],"assistant",ui.notice.get());self.assertNotEqual(ui.metrics["count"].get(),"—");self.assertEqual(ui.metrics["gpu"].get(),"Unavailable")
                self.assertIn("NEURAFLUX",ui.transcript.get("1.0","end"));self.assertEqual(len(browser),0)
                ui.mode.set(MODES[2]);ui.max_tokens.set("2");ui.prompt.insert("1.0","[1,2]");ui.send_button.invoke();window.after(100,wait_tokens)
            except BaseException as exc:fail(exc)
        def wait_tokens():
            try:
                ui=instances[0]
                if ui.busy:window.after(100,wait_tokens);return
                self.assertEqual(ui.turns[-1]["role"],"assistant",ui.notice.get());response=local_api(ui.port,ui.token,"/v1/generate",{"tokens":[1,2],"max_new_tokens":2});self.assertEqual(json.loads(ui.turns[-1]["text"]),response["tokens"])
                ui.chat_menu.invoke("Save transcript");raw=history_path.read_bytes();self.assertNotIn(ui.token.encode(),raw);self.assertEqual(len(validate_history(json.loads(raw))),4)
                from .exchange_journal import Journal
                self.assertEqual(Journal(Path(self.tmp.name)/"desktop.sqlite3").turns(ui.history_id),ui.turns)
                old_id=ui.history_id;old_turns=list(ui.turns)
                project=ui.journal.create_project("Fixture Project")
                ui.refresh_sidebar();ui.project_filter.set("Fixture Project");ui.refresh_sidebar()
                ui.move_current();self.assertEqual(ui.journal.list_chats(project,all_chats=False)[0][0],old_id)
                ui.sidebar_new.invoke();self.assertEqual(ui.turns,[])
                self.assertEqual(len(ui.chat_rows),1)
                ui.chat_list.selection_clear(0,"end");ui.chat_list.selection_set(0);ui.select_sidebar_chat()
                self.assertEqual(ui.history_id,old_id);self.assertEqual(ui.turns,old_turns)
                ui.sidebar_new.invoke();self.assertEqual(ui.turns,[])
                ui.chat_menu.invoke("Open transcript");self.assertEqual(len(ui.turns),4)
                port,token=ui.port,ui.token;old_session,old_info=ui.session,ui.info
                # Corrupt only synthetic fixture after admission: real guard failure must
                # invalidate native readiness, stop engine and clear stale metrics.
                with self.model.open("ab") as stream:stream.write(b"\0")
                ui.mode.set(MODES[1]);ui.prompt.insert("1.0","Hello");ui.send_button.invoke()
                def wait_fault():
                    try:
                        if ui.busy or ui.proc is not None:window.after(100,wait_fault);return
                        self.assertFalse(engine_ready(port,token));self.assertEqual(ui.endpoint.get(),"Start a model to enable the local API")
                        self.assertIn("Engine stopped",ui.notice.get());ui.events.put(("ready",old_session,port,old_info));ui.events.put(("result",old_session,response));window.after(200,check_idle)
                    except BaseException as exc:fail(exc)
                def check_idle():
                    try:
                        self.assertIsNone(ui.info);self.assertIsNone(ui.token);self.assertIsNone(ui.port);self.assertTrue(all(v.get()=="—" for v in ui.metrics.values()))
                        window.after_cancel(timeout_id);completed.append(True);ui.dispose()
                    except BaseException as exc:fail(exc)
                window.after(100,wait_fault)
            except BaseException as exc:fail(exc)
        def timeout():
            if not completed:fail(RuntimeError("native GUI acceptance timed out"))
        timeout_id=window.after(20000,timeout)
        with patch.dict(os.environ,{"NEURAFLUX_NO_HISTORY":"0","NEURAFLUX_DESKTOP_HISTORY_DB":str(Path(self.tmp.name)/"desktop.sqlite3"),"NEURAFLUX_REDIS_URL":""}),patch("tkinter.Tk",return_value=window),patch("inference_engine.native_studio.NativeStudio",side_effect=construct),patch("inference_engine.auto_profile.probe_gpu",return_value=(0,"CPU acceptance")),patch("tkinter.filedialog.askopenfilename",side_effect=[str(self.model),str(history_path)]),patch("tkinter.filedialog.asksaveasfilename",return_value=str(history_path)),patch("tkinter.messagebox.askyesno",return_value=True),patch("webbrowser.open_new_tab",side_effect=lambda url:browser.append(url) or True):
            from .desktop_launcher import main
            self.assertEqual(main(),0)
        if errors:raise errors[0]
        self.assertTrue(completed)

if __name__=="__main__":unittest.main()
