"""Bounded lower-VRAM retries without relaxing the driver's reserve."""
import unittest
from dataclasses import replace
from .auto_profile import AutoProfile,retry_auto_profile

class TestRetry(unittest.TestCase):
    def setUp(self):
        self.p=AutoProfile(512,7168,2560,"nvrtc.dll","bundle-graph",120,"",("a"*64,"b"*64),prefill_block=8,adaptive_stream_lookup=True)
    def test_explicit_memory_error_retains_gpu_then_cpu(self):
        p=retry_auto_profile(self.p,"CUDA budget plus physical reserve not available",0)
        self.assertEqual(p.backend,"hybrid")
        self.assertEqual(p.gpu_mib,2304)
        self.assertEqual(p.ram_mib,self.p.ram_mib)
        self.assertEqual(p.nvrtc_pins,self.p.nvrtc_pins)
        self.assertEqual(p.prefill_block,4)
        self.assertFalse(p.adaptive_stream_lookup)
        q=retry_auto_profile(p,"CUDA physical reserve",1)
        self.assertEqual((q.gpu_mib,q.backend,q.nvrtc_pins),(0,"hybrid",None))
        self.assertIsNone(retry_auto_profile(q,"CUDA physical reserve",2))
    def test_manual_unknown_and_adapter(self):
        self.assertIsNone(retry_auto_profile(self.p,"CUDA physical reserve",0,manual=True))
        self.assertIsNone(retry_auto_profile(self.p,"Model checksum mismatch",0))
        self.assertEqual(retry_auto_profile(self.p,"NVRTC missing",0).gpu_mib,0)
        adapter=replace(self.p,adapter=("a","b",256),backend="hybrid")
        self.assertIsNone(retry_auto_profile(adapter,"CUDA physical reserve",0).nvrtc_pins)
        self.assertEqual(retry_auto_profile(adapter,"CUDA physical reserve",0).adapter,adapter.adapter)

