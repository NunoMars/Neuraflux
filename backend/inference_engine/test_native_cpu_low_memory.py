import hashlib,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
from .auto_profile import AutoProfile,select_candidate_native_cpu_q8
from .native_cpu_low_memory import *
from .standalone import validate_options,parser

class LowMemoryQualification(unittest.TestCase):
    def test_exact_layout_actual_header(self):
        path=Path.home()/"neuravium-deployment-aware-assets-20261229/mistral7b-q8-v1/mistral7b.Q8_0.gguf"
        if not path.is_file():self.skipTest("local immutable model not available")
        receipt=verify_layout(path,512)
        self.assertEqual(receipt["placement"],EXPECTED)
        self.assertEqual(receipt["tier_sha256"],TIER_SHA)
        self.assertEqual(receipt["host_payload_mib"],5252.671875)
        self.assertLess(receipt["host_payload_mib"],WEIGHT_MIB)
        with self.assertRaises(ValueError):verify_layout(path,128)
        with self.assertRaises(ValueError):check_actual(EXPECTED,{})

    @unittest.skipUnless(os.name=="nt","Windows only")
    def test_exact_selector_reserves_and_pin_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);model=folder/"test.gguf";model.write_bytes(b"not a model")
            known={k:hashlib.sha256(k.encode()).hexdigest() for k in PINS}
            for k in known:(folder/k).write_bytes(k.encode())
            p=AutoProfile(512,7000,2560,"nvrtc","hybrid",120,"",("a"*64,"b"*64),prefill_block=8,adaptive_stream_lookup=True)
            with patch.dict(os.environ,{EXPERIMENT:"1","NEURAFLUX_NATIVE_CPU_Q8_RUNTIME":td}),patch("inference_engine.native_cpu_low_memory.PINS",known),patch("inference_engine.native_cpu_q8.PINS",known),patch("inference_engine.native_cpu_low_memory.verify_layout") as plan,patch("inference_engine.auto_profile.available_ram",return_value=HOST_PHYSICAL_MIN_MIB*MIB),patch("inference_engine.auto_profile.probe_gpu",return_value=(3962,"NVIDIA GeForce RTX 2050")):
                base=select_experimental_pair(p,model,TARGET_SHA,native=False);native=select_experimental_pair(p,model,TARGET_SHA,native=True)
                self.assertEqual((base.ram_mib,native.ram_mib),(5632,6656));self.assertEqual(native.ram_mib-base.ram_mib,1024);self.assertEqual(HOST_PHYSICAL_MIN_MIB-native.ram_mib,4096+128+896)
                self.assertEqual(native.native_cpu_runtime,str(folder.resolve()));self.assertIsNone(base.native_cpu_runtime);self.assertTrue(native.fused_q8 and base.fused_q8)
                self.assertFalse(native.adaptive_stream_lookup or base.adaptive_stream_lookup);self.assertEqual(plan.call_count,2)
                self.assertEqual(select_candidate_native_cpu_q8(p,model,TARGET_SHA).native_cpu_runtime,str(folder.resolve()))
                with patch("inference_engine.auto_profile.available_ram",return_value=(HOST_PHYSICAL_MIN_MIB-1)*MIB),self.assertRaises(MemoryError):select_experimental_pair(p,model,TARGET_SHA,native=True)
                with patch("inference_engine.auto_profile.probe_gpu",return_value=(3959,"NVIDIA GeForce RTX 2050")),self.assertRaises(MemoryError):select_experimental_pair(p,model,TARGET_SHA,native=True)
                for changed,digest in ((replace(p,context=128),TARGET_SHA),(replace(p,ram_mib=6655),TARGET_SHA),(p,"f"*64)):
                    with self.assertRaises(ValueError):select_experimental_pair(changed,model,digest,native=True)
                with patch.dict(os.environ,{EXPERIMENT:"0"}),self.assertRaises(ValueError):select_experimental_pair(p,model,TARGET_SHA,native=True)
                (folder/next(iter(known))).write_bytes(b"corrupt")
                with self.assertRaises(ValueError):select_experimental_pair(p,model,TARGET_SHA,native=True)

    @unittest.skipUnless(os.name=="nt","Windows only")
    def test_narrow_cli_allowlist(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);model=folder/"test.gguf";model.write_bytes(b"fixture");nvrtc=folder/"nvrtc.dll";nvrtc.write_bytes(b"fixture")
            def args(ram=6656,context=512,sha=TARGET_SHA):
                return parser().parse_args(["serve","--model",str(model),"--sha256",sha,"--context",str(context),"--ram-mib",str(ram),"--gpu-mib","2560","--nvrtc",str(nvrtc),"--nvrtc-sha256","a"*64,"--nvrtc-builtins-sha256","b"*64,"--batch-prefill","--prefill-block","8","--stream-gpu","--q8-batch","--native-cpu-q8",td])
            with patch.dict(os.environ,{EXPERIMENT:"0"}),patch("inference_engine.native_cpu_low_memory.verify_layout") as plan,patch("inference_engine.standalone.available_ram",return_value=HOST_PHYSICAL_MIN_MIB*MIB),patch("inference_engine.auto_profile.probe_gpu",return_value=(3962,"NVIDIA GeForce RTX 2050")):
                validate_options(args());plan.assert_called_once_with(model.resolve(),512)
                for a in (args(6655),args(6657),args(8192),args(context=128),args(sha="f"*64)):
                    with self.assertRaises(ValueError):validate_options(a)
                with patch("inference_engine.standalone.available_ram",return_value=(HOST_PHYSICAL_MIN_MIB-1)*MIB),self.assertRaises(MemoryError):
                    validate_options(args())
                self.assertEqual(plan.call_count,1)
