import hashlib,tempfile,unittest
from pathlib import Path
from .tree_stream import decode_compact_tree
from .tree_verification import TreeGGUF
from .gguf_direct import GGUFEngine
from .test_standalone import make_gguf
import numpy as np

class StreamTreeTests(unittest.TestCase):
    def test_exact_stream_and_end_position(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.gguf';sha=make_gguf(p,quant_kind='q4_0')
            kw=dict(expected_sha=sha,context=32,ram_budget=64*2**20,single_prefill_rows=16)
            prompt=[1,2,3]
            with GGUFEngine(p,**kw) as a,TreeGGUF(p,**kw) as b:
                current=a.batch_step(prompt)[-1];ids=[];trace=hashlib.sha256()
                for i in range(12):
                    t=int(current.argmax());ids.append(t);trace.update(current.tobytes())
                    if i<11:current=a.step(t)
                def fetch(hist,n,probs):
                    pos=len(hist)-len(prompt);ts=ids[pos:pos+n]
                    return dict(tokens=ts,completion_probabilities=[dict(id=t,logprob=-.01,top_logprobs=[dict(id=(t+1)%64,logprob=-3)]) for t in ts])
                frames=[]
                got=decode_compact_tree(b,b.batch_step(prompt)[-1],prompt,len(ids),fetch=fetch,on_token=frames.append)
                self.assertEqual(got['tokens'],ids);self.assertEqual(got['logits_sha256'],trace.hexdigest())
                self.assertEqual(frames,[tuple(ids[:i]) for i in range(1,len(ids)+1)])
                self.assertEqual(a.pos,b.pos)
                np.testing.assert_array_equal(a.step(ids[-1]),b.step(ids[-1]))
    def test_stop_within_verified_prefix(self):
        import numpy as np
        class E:
            pos=3
            def verify_tree(self,anchor,t):
                self.pos+=4
                return [2,3,4],np.array([[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]],dtype='f4'),np.array([1,0,0,0,0],dtype='f4')
            def rewind(self,p):self.pos=p
        e=E()
        def fetch(hist,n,probs):
            t=[2,3,4,0][:n]
            return dict(tokens=t,completion_probabilities=[dict(id=x,logprob=-.01,top_logprobs=[]) for x in t])
        got=decode_compact_tree(e,np.array([0,1,0,0,0],dtype='f4'),[0,0,0],6,fetch=fetch,stop_token=3)
        self.assertEqual(got['tokens'],[1,2,3]);self.assertEqual(e.pos,5)
