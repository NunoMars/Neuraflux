import hashlib,tempfile,unittest
from pathlib import Path
import numpy as np
from .compact_adapter_tree import CompactAdapterMixin
from .tree_verification import TreeGGUF
from .adapter_gguf import AdapterGGUFEngine,export_adapter
from .gguf_direct import describe
from .test_standalone import make_gguf
from .tree_stream import decode_compact_tree

class FixtureTree(CompactAdapterMixin,TreeGGUF):pass

class CompactAdapterTests(unittest.TestCase):
    def test_exact_verified_adapter_path(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.gguf';sha=make_gguf(p,quant_kind='q4_0');cfg,_=describe(p,sha,32)
            shape=cfg.shapes()['b0.v'];rng=np.random.default_rng(42)
            a=rng.standard_normal((2,shape[1])).astype(np.float32)*.05;b=rng.standard_normal((shape[0],2)).astype(np.float32)*.05
            ad=Path(d)/'adapter';adh=export_adapter(ad,sha,cfg,{'b0.v':(a,b,2.)})
            kw=dict(expected_sha=sha,context=32,ram_budget=64*2**20,adapter_dir=ad,adapter_sha=adh,adapter_ram_budget=2**20,single_prefill_rows=8)
            prompt=[1,2,3]
            with AdapterGGUFEngine(p,**kw) as a,FixtureTree(p,**kw) as tree:
                # The reference uses serial LoRA rows. The compact tree must
                # verify the same per-position calculations and KV path.
                for t in prompt:logits=a.step(t)
                for t in prompt:cur=tree.step(t)
                np.testing.assert_array_equal(logits,cur);ids=[];trace=hashlib.sha256()
                for i in range(12):
                    token=int(logits.argmax());ids.append(token);trace.update(logits.tobytes())
                    if i<11:logits=a.step(token)
                def fetch(hist,n,probs):
                    ts=ids[len(hist)-len(prompt):len(hist)-len(prompt)+n]
                    return dict(tokens=ts,completion_probabilities=[dict(id=t,logprob=-.001,top_logprobs=[]) for t in ts])
                got=decode_compact_tree(tree,cur,prompt,12,fetch=fetch)
                self.assertEqual(got['tokens'],ids);self.assertEqual(got['logits_sha256'],trace.hexdigest());self.assertGreater(tree.adapter_calls,0)
                self.assertEqual(a.pos,tree.pos);np.testing.assert_array_equal(a.step(ids[-1]),tree.step(ids[-1]))
