import tempfile,unittest
from pathlib import Path
import numpy as np
from .tree_verification import TreeGGUF
from .gguf_direct import GGUFEngine
from .test_standalone import make_gguf
from .runtime import Config

class TreeTests(unittest.TestCase):
    def test_exact_shared_prefix_and_siblings(self):
        for kind in ('q4_0','q8_0'):
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'fixture.gguf';sha=make_gguf(path,quant_kind=kind,config=Config(64,32,3,4,2,64,32))
                kwargs=dict(expected_sha=sha,context=32,ram_budget=64*2**20,single_prefill_rows=16)
                with GGUFEngine(path,**kwargs) as base:
                    current=base.batch_step([1,2,3])[-1];anchor=int(current.argmax())
                    current=base.step(anchor);good=[];expected=[]
                    for _ in range(5):
                        expected.append(current.copy());t=int(current.argmax());good.append(t);current=base.step(t)
                    following=base.step(int(current.argmax()))
                    for order in (True,False):
                        with TreeGGUF(path,**kwargs) as e:
                            e.batch_step([1,2,3]);children=[];parent=0
                            for t in good:
                                wrong=(t+1)%e.cfg.vocab
                                if order:children.append((parent,wrong))
                                children.append((parent,t));parent=len(children)
                                if not order:children.append((children[parent-1][0],wrong))
                            ids,logits,nxt=e.verify_tree(anchor,children)
                            self.assertEqual(ids,good)
                            np.testing.assert_array_equal(logits,np.array(expected))
                            np.testing.assert_array_equal(nxt,current)
                            self.assertEqual(e.pos,9)
                            np.testing.assert_array_equal(e.step(int(nxt.argmax())),following)
    def test_reject_bad_tree_and_preserve_kv(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.gguf';sha=make_gguf(path)
            with TreeGGUF(path,expected_sha=sha,context=32,ram_budget=32*2**20,single_prefill_rows=8) as e:
                e.batch_step([1,2]);old=e.kv.copy()
                for children in ([],[(1,2)],[(0,2),(0,2)],[(0,True)],[(0,i) for i in range(8)]):
                    with self.assertRaises(ValueError):e.verify_tree(1,children)
                    self.assertEqual(e.pos,2);np.testing.assert_array_equal(e.kv,old)
    def test_rejected_siblings_leave_next_token_exact(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.gguf';sha=make_gguf(p,quant_kind='q4_0')
            kw=dict(expected_sha=sha,context=32,ram_budget=32*2**20,single_prefill_rows=8)
            with GGUFEngine(p,**kw) as a,TreeGGUF(p,**kw) as b:
                x=a.batch_step([1,2])[-1];b.batch_step([1,2]);anchor=int(x.argmax());y=a.step(anchor)
                t=int(y.argmax());ids,_,nxt=b.verify_tree(anchor,[(0,(t+1)%64),(1,3),(0,(t+2)%64)])
                self.assertEqual(ids,[]);np.testing.assert_array_equal(nxt,y)
                np.testing.assert_array_equal(a.step(t),b.step(t))
