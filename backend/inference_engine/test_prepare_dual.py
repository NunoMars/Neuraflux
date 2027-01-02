"""Local mirror preparation; no actual large model allocation in CI."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from importlib.resources import files
from .dual_route_13b import copy_verified_tails,verify_tail_bytes,INDEX_SHA,SHA
from .packed import ALIGN

class PrepareDualTest(unittest.TestCase):
    def test_published_metadata_only(self):
        raw=files('inference_engine').joinpath('dual_13b_index.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),INDEX_SHA)
        idx=json.loads(raw);self.assertEqual(idx['source_sha256'],SHA);self.assertEqual(idx['payload'],2368880640);self.assertEqual(len(idx['tensors']),63)
    def test_published_yi_metadata_only(self):
        from .yi34b_route import TARGET_SHA,INDEX_SHA
        raw=files('inference_engine').joinpath('yi34b_index.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),INDEX_SHA)
        idx=json.loads(raw);self.assertEqual(idx['source_sha256'],TARGET_SHA);self.assertEqual(idx['payload'],5276565504);self.assertEqual(len(idx['tensors']),172)
    def test_explicit_q4_selection(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);model=base/'model';record={'cut':4,'tail':5,'offset':0};data=b'helloworld';model.write_bytes(data)
            manifest={'tensors':{'a':{'offset':0}}};index={'tiers':{'a':'disk'},'payload':ALIGN,'tensors':{'a':dict(record,sha256=hashlib.sha256(data[4:9]).hexdigest())}}
            raw=json.dumps(index).encode();dst=base/'ok'
            def choose(m,t,cap):
                self.assertEqual(cap,6*2**30);return {'a':record},ALIGN
            with patch('shutil.disk_usage',return_value=SimpleNamespace(free=100*ALIGN)):
                self.assertEqual(copy_verified_tails(model,dst,manifest,index,raw,reserve=ALIGN,selection=choose,cap=6*2**30),ALIGN)
                self.assertEqual((dst/'tails.bin').read_bytes(),data[4:9]+bytes(ALIGN-5))

    def test_creation_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);model=base/'model';record={'cut':4,'tail':5,'offset':0};data=b'helloworld';model.write_bytes(data)
            manifest={'tensors':{'a':{'offset':0}}};index={'tiers':{'a':'disk'},'payload':ALIGN,'tensors':{'a':dict(record,sha256=hashlib.sha256(data[4:9]).hexdigest())}}
            raw=json.dumps(index).encode();dst=base/'ok'
            with patch('inference_engine.dual_nvme_gguf.stripe_selection',return_value=({'a':record},ALIGN)),patch('shutil.disk_usage',return_value=SimpleNamespace(free=100*ALIGN)):
                self.assertEqual(copy_verified_tails(model,dst,manifest,index,raw,reserve=ALIGN),ALIGN)
                self.assertEqual((dst/'tails.bin').read_bytes(),data[4:9]+bytes(ALIGN-5));self.assertEqual((dst/'index.json').read_bytes(),raw)
                self.assertEqual(model.read_bytes(),data)
                verify_tail_bytes(dst/"tails.bin",index)
                (dst/"tails.bin").write_bytes(b"X"+data[5:9]+bytes(ALIGN-5))
                with self.assertRaisesRegex(ValueError,"payload verification"):verify_tail_bytes(dst/"tails.bin",index)
                (dst/"tails.bin").write_bytes(data[4:9]+bytes(ALIGN-5))
                with self.assertRaises(ValueError):copy_verified_tails(model,dst,manifest,index,raw,reserve=ALIGN)
                self.assertEqual((dst/'index.json').read_bytes(),raw)
                model.write_bytes(b'helloXXXX!');bad=base/'bad'
                with self.assertRaisesRegex(ValueError,'tail pin'):copy_verified_tails(model,bad,manifest,index,raw,reserve=ALIGN)
                self.assertFalse(bad.exists())
            with patch('inference_engine.dual_nvme_gguf.stripe_selection',return_value=({'a':record},ALIGN)),patch('shutil.disk_usage',return_value=SimpleNamespace(free=ALIGN)):
                with self.assertRaises(ValueError):copy_verified_tails(model,base/'no-space',manifest,index,raw,reserve=ALIGN)
                self.assertFalse((base/'no-space').exists())
