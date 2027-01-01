"""Only the qualified artifact selects the fused Q8 Studio route."""
import tempfile,unittest,sys
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from .auto_profile import AutoProfile,select_verified_fused_q8,_FUSED_Q8_SHA
from .standalone import MIB

class TestFusedRoute(unittest.TestCase):
    @unittest.skipUnless(sys.platform=="win32","qualified Windows CUDA route")
    def test_hash_hardware_and_placement_gate(self):
        p=AutoProfile(512,7168,2560,"nvrtc", "hybrid",120,"",("a","b"),prefill_block=8,adaptive_stream_lookup=True)
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"test.gguf";f.write_bytes(b"fixture")
            with patch("inference_engine.auto_profile.probe_gpu",return_value=(3962,"NVIDIA GeForce RTX 2050")),patch("inference_engine.auto_profile.available_ram",return_value=12000*MIB),patch("inference_engine.auto_profile.parse",return_value={}),patch("inference_engine.gguf_direct.describe_header",return_value=(None,{})),patch("inference_engine.standalone.placement_for",return_value={"disk_weights":0,"gpu_weights":2000}):
                q=select_verified_fused_q8(p,f,_FUSED_Q8_SHA)
                self.assertTrue(q.fused_q8);self.assertEqual(q.gpu_mib,p.gpu_mib);self.assertTrue(q.adaptive_stream_lookup)
                for other in (replace(p,ram_mib=7167),replace(p,gpu_mib=2304),replace(p,prefill_block=4),replace(p,adapter=("a","b",256))):
                    self.assertIs(select_verified_fused_q8(other,f,_FUSED_Q8_SHA),other)
                self.assertIs(select_verified_fused_q8(p,f,"0"*64),p)
            with patch("inference_engine.auto_profile.probe_gpu",return_value=(3962,"Other GPU")):
                self.assertIs(select_verified_fused_q8(p,f,_FUSED_Q8_SHA),p)

