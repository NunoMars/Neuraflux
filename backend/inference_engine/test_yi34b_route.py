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
        from .yi34b_route import COMPACT_TOTAL,TRAINED_ADAPTER_MIB
        from .auto_profile import automatic_retained_prefix
        p=AutoProfile(256,8960,2560,'fixture','hybrid',120,'fixture',('a','b'),adapter=('fixture','a'*64,8))
        with patch.dict(os.environ,{'NEURAFLUX_YI34B_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.yi34b_route.read_config',return_value={'pack':'C:/pack','policy':'compact7'}),patch('inference_engine.yi34b_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.yi34b_route.admit_compact_adapter',return_value=131072),patch('inference_engine.auto_profile.available_ram',return_value=(COMPACT_TOTAL+TRAINED_ADAPTER_MIB+4900)*MIB),patch('inference_engine.yi34b_route.physical_disk_numbers',side_effect=[{1},{0}]):
            q=select_verified_yi34b(p,'E:/model',TARGET_SHA);self.assertEqual(q.ram_mib,COMPACT_TOTAL+TRAINED_ADAPTER_MIB);self.assertEqual(q.adapter[2],TRAINED_ADAPTER_MIB);self.assertTrue(automatic_retained_prefix(q,TARGET_SHA))

    def test_generic_compact_adapter_admission(self):
        import hashlib,json
        from .yi34b_route import admit_compact_adapter
        row={'rank':4,'alpha':8.0,'A':{'bytes':114688,'sha256':'a'*64},'B':{'bytes':16384,'sha256':'b'*64}}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json'
            def write(m):
                b=json.dumps(m).encode();p.write_bytes(b);return hashlib.sha256(b).hexdigest()
            m={'schema':1,'base_sha256':TARGET_SHA,'layout':'direct_gguf_rows','targets':{'b13.v':row}}
            h=write(m);self.assertEqual(admit_compact_adapter(d,h),131072)
            with self.assertRaises(ValueError):admit_compact_adapter(d,'0'*64)
            for k in ('b60.v','b0.ffn_gate','b01.v'):
                m['targets']={k:row};h=write(m)
                with self.assertRaises(ValueError):admit_compact_adapter(d,h)
            m['targets']={'b13.v':row};row['rank']=5;h=write(m)
            with self.assertRaises(ValueError):admit_compact_adapter(d,h)
            row['rank']=4;row['A']['bytes']-=4;h=write(m)
            with self.assertRaises(ValueError):admit_compact_adapter(d,h)
            row['A']['bytes']+=4;m['base_sha256']='0'*64;h=write(m)
            with self.assertRaises(ValueError):admit_compact_adapter(d,h)
    def test_yi_launcher_generic_manifest_without_private_pin(self):
        from .desktop_launcher import launch_command
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.gguf';p.write_bytes(b'fixture');digest='1'*64
            with patch('inference_engine.standalone.validate_options'):
                cmd=launch_command(p,TARGET_SHA,256,7232,2528,'fixture',port=0,desktop_private=True,pins=('2'*64,'3'*64),adapter=(d,digest,64),prefill_block=16,verified_stream_lookup=True,adaptive_stream_lookup=True,retain_generated_prefix=True,yi34b_config='fixture.json')
            self.assertIn('--yi34b-config',cmd);self.assertEqual(cmd[cmd.index('--adapter-sha')+1],digest)
            with patch('inference_engine.standalone.validate_options'):
                with self.assertRaises(ValueError):launch_command(p,TARGET_SHA,256,7232,2528,'fixture',port=0,desktop_private=True,pins=('2'*64,'3'*64),adapter=(d,digest,63),prefill_block=16,verified_stream_lookup=True,adaptive_stream_lookup=True,retain_generated_prefix=True,yi34b_config='fixture.json')

    def test_all_value_layers_maximum_and_group_conflict(self):
        import json,hashlib
        from .yi34b_route import admit_compact_adapter
        from .q4_exact_hybrid import ExactQ4HybridGGUF
        from .desktop_launcher import adapter_selection
        row={'rank':4,'alpha':8.0,'A':{'bytes':114688,'sha256':'a'*64},'B':{'bytes':16384,'sha256':'b'*64}}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json';raw=json.dumps({'schema':1,'base_sha256':TARGET_SHA,'layout':'direct_gguf_rows','targets':{f'b{i}.v':row for i in range(60)}}).encode();p.write_bytes(raw);sha=hashlib.sha256(raw).hexdigest()
            self.assertEqual(admit_compact_adapter(d,sha),7864320);self.assertEqual(adapter_selection(p,TARGET_SHA,8960)[2],12)
            self.assertNotIn((1024,7168),ExactQ4HybridGGUF.cpu_shapes)
            with patch.object(ExactQ4HybridGGUF,'cpu_shapes',{(1024,7168)}):
                with self.assertRaises(ValueError):admit_compact_adapter(d,sha)
