import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from .compact13_route import TARGET_SHA,TOTAL,GPU,PHYSICAL,OpenLlamaDraft,read_config
from .auto_profile import AutoProfile,select_verified_compact13,retry_auto_profile
from .standalone import MIB

class Compact13Tests(unittest.TestCase):
    def test_explicit_profile_admitted(self):
        p=AutoProfile(512,TOTAL,GPU,'fixture','hybrid',120,'fixture',('a','b'))
        with patch.dict(os.environ,{'NEURAFLUX_COMPACT13_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.compact13_route.read_config',return_value={'pack':'C:/pack'}),patch('inference_engine.compact13_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.auto_profile.available_ram',return_value=PHYSICAL*MIB),patch('inference_engine.compact13_route.physical_disk_numbers',side_effect=[{1},{0}]):
            q=select_verified_compact13(p,'E:/model',TARGET_SHA)
            self.assertEqual(q.ram_mib,TOTAL);self.assertEqual(q.gpu_mib,GPU);self.assertEqual(q.context,512);self.assertEqual(q.prefill_block,8)
            self.assertIsNotNone(q.compact13_config);self.assertIsNone(q.dual_nvme);self.assertIsNone(retry_auto_profile(q,'physical admission',0))
    def test_no_override_if_memory_unavailable(self):
        p=AutoProfile(512,TOTAL,GPU,'fixture','hybrid',120,'fixture',('a','b'))
        with patch.dict(os.environ,{'NEURAFLUX_COMPACT13_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.compact13_route.read_config',return_value={'pack':'C:/pack'}),patch('inference_engine.compact13_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.auto_profile.available_ram',return_value=(PHYSICAL-1)*MIB):
            self.assertIsNone(select_verified_compact13(p,'E:/model',TARGET_SHA).compact13_config)
    def test_reject_duplicate_config_keys(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'profile.json';f.write_text('{"pack":"first","pack":"other","draft_model":"x","runtime_dir":"y"}')
            with self.assertRaises(ValueError):read_config(f)
    def test_draft_mapping_and_context(self):
        from .draft_vocab import DraftVocabulary
        draft=object.__new__(OpenLlamaDraft);draft.model='draft';self.assertEqual(draft.context,512)
        with patch.object(DraftVocabulary,'from_gguf',return_value=DraftVocabulary((1,0),(1,0))):
            with self.assertRaises(ValueError):draft.verify_target('target')
        with patch.object(DraftVocabulary,'from_gguf',return_value=DraftVocabulary((0,1),(0,1))):draft.verify_target('target')
    def test_adapter_admission_exact_geometry_and_budget(self):
        import hashlib,json
        from .compact13_route import admit_compact_adapter,TRAINED_ADAPTER_MIB
        from .auto_profile import automatic_retained_prefix
        with tempfile.TemporaryDirectory() as d:
            row={'rank':4,'alpha':8.0,'A':{'bytes':81920,'sha256':'a'*64},'B':{'bytes':81920,'sha256':'b'*64}}
            m={'schema':1,'base_sha256':TARGET_SHA,'layout':'direct_gguf_rows','targets':{'b39.v':row}}
            f=Path(d)/'manifest.json';b=json.dumps(m).encode();f.write_bytes(b);sha=hashlib.sha256(b).hexdigest()
            self.assertEqual(admit_compact_adapter(d,sha),163840)
            p=AutoProfile(512,TOTAL+TRAINED_ADAPTER_MIB,GPU,'fixture','hybrid',120,'fixture',('a','b'),adapter=(d,sha,8))
            with patch.dict(os.environ,{'NEURAFLUX_COMPACT13_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.compact13_route.read_config',return_value={'pack':'C:/pack'}),patch('inference_engine.compact13_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.auto_profile.available_ram',return_value=PHYSICAL*MIB),patch('inference_engine.compact13_route.physical_disk_numbers',side_effect=[{1},{0}]):
                q=select_verified_compact13(p,'E:/model',TARGET_SHA);self.assertEqual(q.ram_mib,TOTAL+TRAINED_ADAPTER_MIB);self.assertEqual(q.adapter[2],TRAINED_ADAPTER_MIB);self.assertTrue(automatic_retained_prefix(q,TARGET_SHA))
            from dataclasses import replace
            with patch.dict(os.environ,{'NEURAFLUX_COMPACT13_PROFILE':'fixture.json'}),patch('inference_engine.auto_profile.sys.platform','win32'),patch('inference_engine.compact13_route.read_config',return_value={'pack':'C:/pack'}),patch('inference_engine.compact13_route.gpu_sample',return_value=(3962,55,0)),patch('inference_engine.auto_profile.available_ram',return_value=PHYSICAL*MIB):
                q=select_verified_compact13(replace(p,ram_mib=TOTAL),'E:/model',TARGET_SHA);self.assertIsNone(q.compact13_config)
            m['targets']={'b40.v':row};b=json.dumps(m).encode();f.write_bytes(b)
            with self.assertRaises(ValueError):admit_compact_adapter(d,hashlib.sha256(b).hexdigest())
    def test_all_value_layers_maximum(self):
        import json,hashlib
        from .compact13_route import admit_compact_adapter,Tree13B
        from .desktop_launcher import adapter_selection
        row={'rank':4,'alpha':8.0,'A':{'bytes':81920,'sha256':'a'*64},'B':{'bytes':81920,'sha256':'b'*64}}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json';raw=json.dumps({'schema':1,'base_sha256':TARGET_SHA,'layout':'direct_gguf_rows','targets':{f'b{i}.v':row for i in range(40)}}).encode();p.write_bytes(raw);sha=hashlib.sha256(raw).hexdigest()
            self.assertEqual(admit_compact_adapter(d,sha),6553600);self.assertEqual(adapter_selection(p,TARGET_SHA,8960)[2],11)
            self.assertFalse(hasattr(Tree13B,'cpu_shapes'))
            with patch.object(Tree13B,'cpu_shapes',{(5120,5120)},create=True):
                with self.assertRaises(ValueError):admit_compact_adapter(d,sha)
