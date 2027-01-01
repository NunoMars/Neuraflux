"""Native Studio adapter loading, bound base and isolated conversation identity."""
import hashlib,json,os,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .desktop_launcher import adapter_selection,launch_command
from .conversation import MODES,make_payload
from .adapter_gguf import export_adapter
from .runtime import Config
from .test_standalone import make_gguf

class FineTunedStudio(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.model=self.root/"base.gguf"
        self.cfg=Config(290,32,1,4,2,64,128)
        self.sha=make_gguf(self.model,config=self.cfg,yi_chat=True)
        self.adapter=self.root/"trained"
        shape=self.cfg.shapes()["b0.v"]
        self.digest=export_adapter(self.adapter,self.sha,self.cfg,{"b0.v":(np.full((2,shape[1]),.02,np.float32),np.full((shape[0],2),.03,np.float32),4.)})
        self.manifest=self.adapter/"manifest.json"
    def test_verified_selection(self):
        selection=adapter_selection(self.manifest,self.sha,32)
        self.assertEqual(selection[1],self.digest)
        self.assertEqual(selection[2],8)
        cmd=launch_command(self.model,self.sha,32,32,port=0,desktop_private=True,adapter=selection)
        self.assertIn(self.digest,cmd);self.assertIn("--prefix-cache",cmd);self.assertNotIn("--prefer-pinned-io",cmd)
        with self.assertRaises(ValueError):adapter_selection(self.manifest,"0"*64,32)
        with self.assertRaises(MemoryError):adapter_selection(self.manifest,self.sha,8)
    def test_history_does_not_cross_adapters(self):
        h=hashlib.sha256(("neuraflux-adapter:"+self.sha+":"+self.digest).encode()).hexdigest()
        turns=[{"role":"user","text":"old base","mode":MODES[0],"model_sha256":self.sha},{"role":"assistant","text":"base response","mode":MODES[0],"model_sha256":self.sha},{"role":"user","text":"old adapter","mode":MODES[0],"model_sha256":h},{"role":"assistant","text":"adapter response","mode":MODES[0],"model_sha256":h}]
        route,payload=make_payload("new",MODES[0],turns,self.sha,1,128,290,"yi-chatml-v1",history_model_sha=h)
        self.assertEqual(payload["model"],self.sha)
        self.assertEqual([x["content"] for x in payload["messages"]],["old adapter","adapter response","new"])
    def test_actual_native_widgets(self):
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            window=tk.Tk();window.withdraw()
        except Exception as exc:self.skipTest(str(exc))
        with patch.dict(os.environ,{"NEURAFLUX_NO_HISTORY":"1"}),patch("inference_engine.auto_profile.probe_gpu",return_value=(0,"CPU fixture")),patch("tkinter.filedialog.askopenfilename",side_effect=[str(self.model),str(self.manifest)]):
            ui=NativeStudio(window)
            try:
                ui.gate_adapter.invoke()
                deadline=time.monotonic()+30
                while ui.info is None and time.monotonic()<deadline:
                    window.update();time.sleep(.02)
                    if not ui.preparing and not ui.loading and ui.info is None:self.fail(ui.notice.get())
                self.assertIsNotNone(ui.info,ui.notice.get())
                self.assertEqual(ui.info["adapter_manifest_sha256"],self.digest)
                ui.mode.set(MODES[0]);ui.max_tokens.set("2")
                ui.prompt.insert("1.0","Hi.");ui.send_button.invoke()
                deadline=time.monotonic()+30
                while ui.busy and time.monotonic()<deadline:window.update();time.sleep(.02)
                self.assertFalse(ui.busy)
                self.assertEqual(ui.turns[-1]["role"],"assistant",ui.notice.get())
                self.assertNotEqual(ui.turns[-1]["model_sha256"],self.sha)
                self.assertEqual(ui.turns[0]["model_sha256"],ui.turns[1]["model_sha256"])
                self.assertEqual(ui.metrics["count"].get(),"2")
                from .desktop_launcher import local_api
                q={"messages":[{"role":"user","content":"Hello repeated prefix"}],"max_tokens":2}
                r={"messages":[{"role":"user","content":"Hello repeated question"}],"max_tokens":2}
                def call(body,cache=None):
                    v=dict(body)
                    if cache:v["cache_session"]=cache
                    return local_api(ui.port,ui.token,"/v1/chat/completions",v,private=True)["neuraflux"]
                cache="a"*32;other="b"*32
                call(q,cache);warm=call(r,cache);cold=call(r)
                self.assertGreater(warm["prefix_cache_tokens"],0)
                self.assertEqual(warm["tokens"],cold["tokens"])
                self.assertEqual(warm["logits_sha256"],cold["logits_sha256"])
                self.assertEqual(warm["adapter_manifest_sha256"],self.digest)
                call(q,cache);cross=call(r,other)
                self.assertEqual(cross["prefix_cache_tokens"],0)
                self.assertEqual(cross["logits_sha256"],cold["logits_sha256"])
            finally:ui.stop();ui.dispose()

if __name__=="__main__":unittest.main()
