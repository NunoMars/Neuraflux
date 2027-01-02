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
