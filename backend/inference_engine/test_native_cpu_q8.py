"""Native CPU Q8 qualification; native binary test is opt-in and does not download."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
from .native_cpu_q8 import CPULibrary, GGMLBorrowedMatvec, PINS, WORK_CAP

class NativeCPUQ8Tests(unittest.TestCase):
    @unittest.skipUnless(os.name=="nt","Windows native library")
    def test_hash_refusal_before_load(self):
        with tempfile.TemporaryDirectory() as d:
            for name in PINS: (Path(d)/name).write_bytes(b"not the verified DLL")
            with patch("ctypes.CDLL") as load:
                with self.assertRaises(ValueError): CPULibrary(d)
                load.assert_not_called()

    @unittest.skipUnless(os.name=="nt" and os.environ.get("NEURAFLUX_TEST_CPU_RUNTIME"),"pinned runtime not configured")
    def test_repeated_owned_native_plan(self):
        lib=CPULibrary(os.environ["NEURAFLUX_TEST_CPU_RUNTIME"])
        raw=np.zeros(34*128+64,np.uint8)
        a=raw[(-raw.ctypes.data)%32:][:34*128]
        for offset in range(0,len(a),34):
            a[offset:offset+2]=np.array([.125],np.float16).view(np.uint8)
            a[offset+2:offset+34]=np.arange(32,dtype=np.uint8)
        a.flags.writeable=False
        digest=hashlib.sha256(a).digest()
        mat=GGMLBorrowedMatvec(a,(4,1024),np.zeros((8,1024),np.float32),lib)
        try:
            x=np.ones((3,1024),np.float32)
            expected=mat.compute(x)
            self.assertEqual(expected.shape,(3,4))
            self.assertGreater(float(expected[0,0]),100)
            actual_mem=mat.b.ggml_used_mem(mat.ctx)
            self.assertLessEqual(mat.plan.work_size,WORK_CAP)
            for _ in range(500):
                np.testing.assert_array_equal(mat.compute(x),expected)
            self.assertEqual(mat.b.ggml_used_mem(mat.ctx),actual_mem)
            self.assertEqual(hashlib.sha256(a).digest(),digest)
            errors=[]
            def cross_thread():
                try:mat.compute(x)
                except RuntimeError as e:errors.append(str(e))
            t=threading.Thread(target=cross_thread);t.start();t.join()
            self.assertEqual(len(errors),1)
        finally:mat.close();lib.close()

    @unittest.skipUnless(os.name=="nt","Windows native library")
    def test_candidate_selection_and_launch(self):
        from dataclasses import replace
        from .auto_profile import AutoProfile,select_candidate_native_cpu_q8,retry_auto_profile
        from .desktop_launcher import launch_command
        from .native_cpu_q8 import TARGET_SHA
        from .standalone import MIB,parser,validate_options
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);model=folder/"model.gguf";model.write_bytes(b"fixture")
            nvrtc=folder/"nvrtc64_test.dll";nvrtc.write_bytes(b"fixture")
            known={name:hashlib.sha256(name.encode()).hexdigest() for name in PINS}
            for name in known:(folder/name).write_bytes(name.encode())
            p=AutoProfile(512,9000,2560,str(nvrtc),"hybrid",120,"",("a"*64,"b"*64),prefill_block=8,adaptive_stream_lookup=True,fused_q8=True)
            with patch.dict(os.environ,{"NEURAFLUX_NATIVE_CPU_Q8_RUNTIME":d}),patch("inference_engine.native_cpu_q8.PINS",known),patch("inference_engine.auto_profile.available_ram",return_value=14000*MIB),patch("inference_engine.auto_profile.probe_gpu",return_value=(3962,"NVIDIA GeForce RTX 2050")),patch("inference_engine.native_cpu_low_memory.verify_layout"),patch("inference_engine.standalone.available_ram",return_value=14000*MIB):
                q=select_candidate_native_cpu_q8(p,model,TARGET_SHA)
                self.assertEqual(q.ram_mib,6656)
                self.assertFalse(q.adaptive_stream_lookup)
                self.assertEqual(q.native_cpu_runtime,str(folder.resolve()))
                self.assertIs(select_candidate_native_cpu_q8(replace(p,ram_mib=6655),model,TARGET_SHA).native_cpu_runtime,None)
                r=retry_auto_profile(q,"native CPU runtime failed",0)
                self.assertIsNone(r.native_cpu_runtime)
                self.assertEqual(r.ram_mib,5632)
                actual_path=os.environ.get("NEURAFLUX_TEST_CPU_MODEL")
                if not actual_path:return
                actual=Path(actual_path)
                self.assertTrue(actual.is_file())
                cmd=launch_command(actual,TARGET_SHA,512,q.ram_mib,q.gpu_mib,q.nvrtc,desktop_private=True,port=0,pins=q.nvrtc_pins,prefill_block=8,fused_q8=True,native_cpu_runtime=q.native_cpu_runtime)
                # launch command's first two/three items are the interpreter/entry.
                self.assertIn("--native-cpu-q8",cmd)
                self.assertNotIn("--prefix-cache",cmd)
                flags=cmd[cmd.index("serve"):]
                args=parser().parse_args(flags+["--verified-stream-lookup"])
                with self.assertRaises(ValueError):validate_options(args)

    def test_adjacent_private_runtime_discovery_only(self):
        from .auto_profile import installed_native_cpu_runtime
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prefix=root/"runtime";prefix.mkdir()
            folder=root/"ggml-cpu";folder.mkdir()
            with patch("inference_engine.auto_profile.sys.platform","win32"),patch("inference_engine.auto_profile.sys.prefix",str(prefix)),patch("inference_engine.auto_profile.sys.executable",str(prefix/"python.exe")):
                self.assertEqual(installed_native_cpu_runtime(),str(folder))
            with patch("inference_engine.auto_profile.sys.platform","win32"),patch("inference_engine.auto_profile.sys.prefix",str(prefix)),patch("inference_engine.auto_profile.sys.executable",str(root/"python.exe")):
                self.assertIsNone(installed_native_cpu_runtime())
            with patch("inference_engine.auto_profile.sys.platform","linux"):
                self.assertIsNone(installed_native_cpu_runtime())
