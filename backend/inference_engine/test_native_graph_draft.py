"""Shared native drafting contracts without GPU hardware."""
import tempfile,unittest,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .native_graph_draft import NativeDraft,TARGET_SHA,DRAFT_SHA
from .standalone import parser,validate_options
class Toy:
    cfg=SimpleNamespace(context=32)
    def __init__(self):self.reset()
    def reset(self):self.history=[]
    def rewind(self,pos):self.history=self.history[:pos]
    def step(self,t):
        self.history.append(t);v=np.zeros(16,dtype=np.float32);v[(t+1)%16]=1;return v
    def batch_step(self,ts):return np.array([self.step(t) for t in ts])
class Bridge:
    def encode_target_prefix(self,ids):return list(ids) if 15 not in ids else None
    def map_draft_prefix(self,ids,cap):return ids[:cap]
class TestNativeGraphDraft(unittest.TestCase):
    def test_isolated_draft_rollback_and_unmapped(self):
        d=Toy();g=SimpleNamespace(scratch="target");p=NativeDraft(d,g,"draft","target",Bridge(),[99],[1,2])
        self.assertEqual(p([99,3],2),([4,5],2));self.assertEqual(d.history,[1,2,3,4,5]);self.assertEqual(g.scratch,"target")
        self.assertEqual(p([99,3,8],2),([9,10],2));self.assertEqual(d.history,[1,2,3,8,9,10]);self.assertEqual(g.scratch,"target")
        self.assertEqual(p([99,3],1),([4],2));self.assertEqual(d.history,[1,2,3,4])
        self.assertEqual(p([99,15],2),([],0));self.assertEqual(g.scratch,"target")
        with self.assertRaises(ValueError):p([100,3],2)
    @unittest.skipUnless(sys.platform=="win32","verified Windows CUDA path")
    def test_cli_pair_and_incompatible_routes(self):
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/"a.gguf";b=Path(td)/"b.gguf";dll=Path(td)/"nvrtc64_fixture.dll"
            for f in (a,b,dll):f.write_bytes(b"fixture")
            flags=["serve","--model",str(a),"--sha256",TARGET_SHA,"--ram-mib","7680","--gpu-mib","2560","--nvrtc",str(dll),"--batch-prefill","--prefill-block","8","--q8-batch","--stream-gpu","--verified-stream-lookup","--adaptive-stream-lookup","--native-draft-model",str(b),"--native-draft-sha",DRAFT_SHA]
            validate_options(parser().parse_args(flags))
            for extra in (["--native-draft-sha","0"*64],["--gpu-mib","2304"],["--ram-mib","7168"],["--direct"],["--prefill-block","4"]):
                with self.assertRaises(ValueError):validate_options(parser().parse_args(flags+extra))

