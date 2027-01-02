import unittest
from types import SimpleNamespace
from .elastic_stream_plan import choose_elastic_plan

class ElasticPlannerTest(unittest.TestCase):
    def fixture(self,scale):
        shapes={"embed":(32000,1024),"head":(32000,1024),"norm":(1024,),"b0.q":(1024,1024),"b0.up":(4096,1024),"b0.down":(1024,4096)}
        sizes={"embed":32000*512*scale,"head":24*2**20*scale,"norm":4096*scale,"b0.q":2*2**20*scale,"b0.up":4*2**20*scale,"b0.down":4*2**20*scale}
        c=SimpleNamespace(context=128,layers=1,width=1024,ffn=4096,vocab=32000,heads=8,kv_bytes=2**20,shapes=lambda:shapes)
        return c,{"source_sha256":"fixture","tensors":{k:{"bytes":n,"shape":shapes[k]} for k,n in sizes.items()}}
    def test_multiple_sizes_and_slots(self):
        for scale in (1,3,7,13,34):
            c,m=self.fixture(scale)
            for slots in (1,2):
                p=choose_elastic_plan(c,m,512*2**20*scale,48*2**20*scale,rows=8,slots=slots)
                self.assertEqual(p.slot_bytes,slots*p.stage_bytes)
                self.assertEqual(p.placement.tiers["head"],"gpu")
                self.assertLess(p.stage_bytes,m["tensors"]["head"]["bytes"])
                self.assertLessEqual(p.placement.ram_weights+p.placement.host_working_upper,512*2**20*scale)
                self.assertLessEqual(p.placement.gpu_weights+p.placement.gpu_scratch,48*2**20*scale)
    def test_reject_tight_memory(self):
        c,m=self.fixture(1)
        with self.assertRaises(MemoryError):choose_elastic_plan(c,m,1024,1024)
