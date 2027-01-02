import os,sys,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from .yi34b_route import TARGET_SHA, TOTAL, GPU, PHYSICAL, read_config, KillOnCloseJob
from .auto_profile import AutoProfile,select_verified_yi34b,retry_auto_profile
from .standalone import MIB,parser,validate_options
from .test_standalone import make_gguf

class Yi34BRouteTests(unittest.TestCase):
    def test_select_only_explicit_verified_profile(self):
        p=AutoProfile(256,8960,2560,'fixture','hybrid',120,'fixture',('a','b'))
        with patch.dict(os.environ,{'NEURAFLUX_YI34B_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.yi34b_route.read_config',return_value={'pack':'C:/pack'}),patch('inference_engine.yi34b_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.auto_profile.available_ram',return_value=PHYSICAL*MIB),patch('inference_engine.yi34b_route.physical_disk_numbers',side_effect=[{1},{0}]):
            q=select_verified_yi34b(p,'E:/model',TARGET_SHA);self.assertEqual(q.ram_mib,TOTAL);self.assertEqual(q.gpu_mib,GPU);self.assertEqual(q.prefill_block,16);self.assertIsNotNone(q.yi34b_config);self.assertIsNone(retry_auto_profile(q,'CUDA physical reserve',0))
        with patch.dict(os.environ,{'NEURAFLUX_YI34B_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.yi34b_route.read_config',side_effect=ValueError('bad')):
            q=select_verified_yi34b(p,'E:/model',TARGET_SHA);self.assertIsNone(q.yi34b_config)
    def test_unqualified_width_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/'fixture.gguf';sha=make_gguf(model)
            args=parser().parse_args(['serve','--model',str(model),'--sha256',sha,'--context','16','--ram-mib','32','--prefill-block','16','--batch-prefill'])
            with self.assertRaises(ValueError):validate_options(args)
    def test_bad_profile_fails_before_paths(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'profile.json';f.write_text('{"policy":"wide","policy":"ramp"}',encoding='utf-8')
            with self.assertRaises(ValueError):read_config(f)
    @unittest.skipUnless(sys.platform=='win32','Windows job')
    def test_child_job_closes_only_own_process(self):
        job=KillOnCloseJob();p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            job.attach(p);self.assertIsNone(p.poll());job.close();p.wait(timeout=5);self.assertIsNotNone(p.poll())
        finally:
            job.close()
            if p.poll() is None:p.terminate();p.wait(timeout=5)
    def test_select_compact_budget(self):
        from .yi34b_route import COMPACT_TOTAL
        p=AutoProfile(256,8960,2560,'fixture','hybrid',120,'fixture',('a','b'))
        with patch.dict(os.environ,{'NEURAFLUX_YI34B_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.yi34b_route.read_config',return_value={'pack':'C:/pack','policy':'compact7'}),patch('inference_engine.yi34b_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.auto_profile.available_ram',return_value=(COMPACT_TOTAL+4900)*MIB),patch('inference_engine.yi34b_route.physical_disk_numbers',side_effect=[{1},{0}]):
            q=select_verified_yi34b(p,'E:/model',TARGET_SHA);self.assertEqual(q.ram_mib,COMPACT_TOTAL);self.assertIsNotNone(q.yi34b_config)
    def test_select_qualified_adapter_and_retain_other_routes(self):
        from .yi34b_route import COMPACT_TOTAL,TRAINED_ADAPTER_SHA,TRAINED_ADAPTER_MIB
        from .auto_profile import automatic_retained_prefix
        p=AutoProfile(256,8960,2560,'fixture','hybrid',120,'fixture',('a','b'),adapter=('fixture',TRAINED_ADAPTER_SHA,8))
        with patch.dict(os.environ,{'NEURAFLUX_YI34B_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.yi34b_route.read_config',return_value={'pack':'C:/pack','policy':'compact7'}),patch('inference_engine.yi34b_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.auto_profile.available_ram',return_value=(COMPACT_TOTAL+TRAINED_ADAPTER_MIB+4900)*MIB),patch('inference_engine.yi34b_route.physical_disk_numbers',side_effect=[{1},{0}]):
            q=select_verified_yi34b(p,'E:/model',TARGET_SHA);self.assertEqual(q.ram_mib,COMPACT_TOTAL+TRAINED_ADAPTER_MIB);self.assertEqual(q.adapter[2],TRAINED_ADAPTER_MIB);self.assertTrue(automatic_retained_prefix(q,TARGET_SHA))
