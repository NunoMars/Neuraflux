"""Desktop route remains opt-in, narrow, and independently admitted in child."""
import hashlib,os,tempfile,unittest,sys,time,subprocess
from importlib.resources import files
from concurrent.futures import Future
from .dual_nvme_gguf import wait_weight
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .auto_profile import AutoProfile,select_verified_dual_13b,retry_auto_profile
from .desktop_launcher import launch_command
from .dual_route_13b import SHA,INDEX_SHA,TOTAL,GPU,PHYSICAL,CONTEXT,MIB,EXPANDED_TOTAL,EXPANDED_PHYSICAL,LOW_TOTAL,LOW_PHYSICAL,choose_dual_total,dual_host_load_reservation

@unittest.skipUnless(sys.platform=="win32","Windows dual-drive route")
class DualStudioTest(unittest.TestCase):
    def test_select_and_reject(self):
        p=AutoProfile(256,8200,GPU,"nvrtc","hybrid",600,"standard",("a","b"),prefill_block=8,adaptive_stream_lookup=True)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.gguf";path.write_bytes(b"mock")
            root=Path(d)/"pack";root.mkdir();(root/"tails.bin").write_bytes(b"mock")
            runtime=Path(d)/"runtime";runtime.mkdir();(runtime/"test.dll").write_bytes(b"mock")
            raw=files("inference_engine").joinpath("dual_13b_index.json").read_bytes();(root/"index.json").write_bytes(raw)
            with patch.dict(os.environ,{"NEURAFLUX_DUAL_NVME_PACK":str(root),"NEURAFLUX_DUAL_NVME_CPU_RUNTIME":str(runtime)}),patch("inference_engine.auto_profile.probe_gpu",return_value=(3962,"NVIDIA GeForce RTX 2050")),patch("inference_engine.auto_profile.available_ram",return_value=PHYSICAL*MIB),patch("inference_engine.gguf.parse",return_value={"metadata":{"llama.context_length":4096}}),patch("inference_engine.dual_route_13b.verify_tail_bytes"),patch("inference_engine.dual_route_13b._regular_path",side_effect=lambda x,**kw:Path(x)),patch("inference_engine.dual_route_13b.physical_disk_numbers",side_effect=lambda x:{1} if x==path else {0}),patch("shutil.disk_usage",return_value=SimpleNamespace(free=16*2**30)),patch("inference_engine.native_cpu_q8.PINS",{"test.dll":hashlib.sha256(b"mock").hexdigest()}):
                q=select_verified_dual_13b(p,path,SHA)
                self.assertEqual(q.dual_nvme,(str(root),INDEX_SHA,str(runtime)))
                self.assertEqual((q.context,q.ram_mib,q.gpu_mib),(CONTEXT,TOTAL,GPU));self.assertTrue(q.fused_q8);self.assertFalse(q.adaptive_stream_lookup)
                self.assertIsNone(retry_auto_profile(q,"GPU physical reserve",0))
                with patch("inference_engine.auto_profile.available_ram",side_effect=[PHYSICAL*MIB,RuntimeError("RAM probe lost")]):
                    refused=select_verified_dual_13b(p,path,SHA)
                    self.assertIsNone(refused.dual_nvme)
                    self.assertIn("standard profile",refused.note)
                with patch("inference_engine.auto_profile.available_ram",return_value=EXPANDED_PHYSICAL*MIB),patch("time.sleep"):
                    expanded=select_verified_dual_13b(replace(p,ram_mib=EXPANDED_TOTAL),path,SHA)
                    self.assertEqual(expanded.ram_mib,EXPANDED_TOTAL)
                with patch("inference_engine.auto_profile.available_ram",return_value=(EXPANDED_PHYSICAL-1)*MIB),patch("time.sleep"):
                    self.assertEqual(select_verified_dual_13b(replace(p,ram_mib=EXPANDED_TOTAL),path,SHA).ram_mib,LOW_TOTAL)
                self.assertIs(select_verified_dual_13b(p,path,"0"*64),p)
                for invalid in (replace(p,ram_mib=TOTAL-1),replace(p,gpu_mib=0),replace(p,nvrtc_pins=None)):
                    self.assertIsNone(select_verified_dual_13b(invalid,path,SHA).dual_nvme)
                with patch("inference_engine.dual_route_13b.physical_disk_numbers",return_value={0}):self.assertIsNone(select_verified_dual_13b(p,path,SHA).dual_nvme)
                (root/"index.json").write_bytes(raw+b" ");self.assertIsNone(select_verified_dual_13b(p,path,SHA).dual_nvme);(root/"index.json").write_bytes(raw)
                with patch("inference_engine.dual_route_13b.verify_tail_bytes",side_effect=ValueError("corrupt payload")):self.assertIsNone(select_verified_dual_13b(p,path,SHA).dual_nvme)
                (runtime/"test.dll").write_bytes(b"tampered");self.assertIsNone(select_verified_dual_13b(p,path,SHA).dual_nvme);(runtime/"test.dll").write_bytes(b"mock")
                with patch.dict(os.environ,{"NEURAFLUX_DUAL_NVME_PACK":""}):self.assertIs(select_verified_dual_13b(p,path,SHA),p)
    def test_elastic_total_never_uses_one_high_sample(self):
        high=EXPANDED_PHYSICAL*MIB
        self.assertEqual(choose_dual_total(EXPANDED_TOTAL,[high]*6),EXPANDED_TOTAL)
        self.assertEqual(choose_dual_total(EXPANDED_TOTAL,[high]*5+[high-1]),LOW_TOTAL)
        self.assertEqual(choose_dual_total(EXPANDED_TOTAL-1,[high]*6),LOW_TOTAL)
        self.assertEqual(choose_dual_total(LOW_TOTAL,[(LOW_PHYSICAL-1)*MIB]*6),TOTAL)
        with self.assertRaises(MemoryError):choose_dual_total(EXPANDED_TOTAL,[(PHYSICAL-1)*MIB]*6)
        with self.assertRaises(ValueError):choose_dual_total(EXPANDED_TOTAL,[high]*5)

    def test_retry_uses_only_lower_qualified_ram_after_admission_refusal(self):
        p=AutoProfile(CONTEXT,EXPANDED_TOTAL,GPU,"nvrtc","hybrid",150,"test",("a","b"),prefill_block=8,fused_q8=True,dual_nvme=("pack",INDEX_SHA,"runtime"))
        with patch("inference_engine.auto_profile.available_ram",return_value=LOW_PHYSICAL*MIB):
            q=retry_auto_profile(p,"13B physical admission",0)
            self.assertEqual(q.ram_mib,LOW_TOTAL);self.assertEqual(q.dual_nvme,p.dual_nvme)
            self.assertIsNone(retry_auto_profile(p,"13B dual host reservation busy",0))
            self.assertIsNone(retry_auto_profile(p,"13B physical admission",0,manual=True))
        with patch("inference_engine.auto_profile.available_ram",return_value=PHYSICAL*MIB):
            self.assertEqual(retry_auto_profile(q,"host budget plus physical reserve not available",1).ram_mib,TOTAL)
            self.assertIsNone(retry_auto_profile(q,"13B physical admission",2))
        with patch("inference_engine.auto_profile.available_ram",side_effect=RuntimeError("measurement unavailable")):
            self.assertIsNone(retry_auto_profile(p,"13B physical admission",0))

    def test_host_reservation_refuses_second_process_and_releases(self):
        child="from inference_engine.dual_route_13b import dual_host_load_reservation\nwith dual_host_load_reservation():\n print('acquired')"
        with dual_host_load_reservation():
            r=subprocess.run([sys.executable,"-c",child],capture_output=True,text=True,timeout=10)
            self.assertNotEqual(r.returncode,0);self.assertIn("dual host reservation busy",r.stderr)
        r=subprocess.run([sys.executable,"-c",child],capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stderr);self.assertIn("acquired",r.stdout)

    def test_child_releases_reservation_on_memory_refusal(self):
        from contextlib import contextmanager
        from .standalone import LocalEngine
        events=[]
        @contextmanager
        def reservation():
            events.append("acquired")
            try:yield
            finally:events.append("released")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.gguf";path.write_bytes(b"mock")
            args=SimpleNamespace(model=path,ram_mib=LOW_TOTAL,reserve_ram_mib=4096,dual_nvme_pack="pack")
            def memory():events.append("sample");return 0
            with patch("inference_engine.dual_route_13b.dual_host_load_reservation",side_effect=reservation),patch("inference_engine.standalone.available_ram",side_effect=memory):
                with self.assertRaisesRegex(MemoryError,"host budget plus physical reserve"):
                    LocalEngine(args)
        self.assertEqual(events,["acquired","sample","released"])

    def test_private_launch_flags(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.gguf";path.write_bytes(b"mock")
            dual=("pack",INDEX_SHA,"runtime")
            with patch("inference_engine.desktop_launcher.Path.stat",return_value=SimpleNamespace(st_mode=0o100644,st_size=13*2**30)),patch("inference_engine.desktop_launcher.Path.resolve",return_value=path),patch("inference_engine.standalone.validate_options"):
                args=dict(port=0,desktop_private=True,pins=("a","b"),prefill_block=8,retain_generated_prefix=True,fused_q8=True,dual_nvme=dual)
                cmd=launch_command(path,SHA,CONTEXT,TOTAL,GPU,"nvrtc",**args)
                for flag in ("--desktop-ready","--dual-nvme-pack","--dual-nvme-cpu-runtime","--tail-prefill-head","--prefix-cache","--retain-generated-prefix","--q8-batch","--direct","--prefetch","--stream-gpu"):self.assertIn(flag,cmd)
                self.assertEqual([cmd[cmd.index(flag)+1] for flag in ("--dual-nvme-pack","--dual-nvme-index-sha","--dual-nvme-cpu-runtime")],list(dual))
                self.assertNotIn("--prefer-pinned-io",cmd)
                for override in ({"retain_generated_prefix":False},{"native_draft":("model","a")},{"adaptive_stream_lookup":True},{"desktop_private":False}):
                    with self.assertRaises(ValueError):launch_command(path,SHA,CONTEXT,TOTAL,GPU,"nvrtc",**(args|override))


class WeightWaitTest(unittest.TestCase):
    def test_deadline_faults_without_waiting(self):
        done=Future();done.set_result(b"same bytes");self.assertEqual(wait_weight(done,time.monotonic()+1),b"same bytes")
        stalled=Future();start=time.monotonic()
        with self.assertRaisesRegex(RuntimeError,"restart required"):wait_weight(stalled,start+0.01)
        self.assertLess(time.monotonic()-start,1);self.assertTrue(stalled.cancelled())
