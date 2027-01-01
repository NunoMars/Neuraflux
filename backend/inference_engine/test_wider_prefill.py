import hashlib,tempfile,unittest
from pathlib import Path
from .continuous_batch import ContinuousGGUF,ContinuousScheduler
from .test_standalone import make_gguf
from .standalone import MIB,available_ram

class WiderPrefill(unittest.TestCase):
    def test_exact_tokens_logits_and_fewer_traversals(self):
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/"fixture.gguf";sha=make_gguf(model)
            def run(rows):
                with ContinuousGGUF(model,expected_sha=sha,context=32,ram_budget=32*MIB,streams=2,pending_limit=3,prefill_rows=rows) as engine:
                    with ContinuousScheduler(engine) as scheduler:
                        for k,offset in enumerate((0,3,7)):
                            scheduler.submit(str(k),[(i+offset)%64 for i in range(22 if k<2 else 4)],2)
                        tokens={str(k):[] for k in range(3)};logits={str(k):hashlib.sha256() for k in range(3)}
                        while scheduler.requests:
                            for event in scheduler.tick():
                                if event.status=="token":
                                    tokens[event.request_id].append(event.token);logits[event.request_id].update(event.logits.tobytes())
                                else:self.assertEqual(event.status,"completed")
                        return tokens,{k:v.hexdigest() for k,v in logits.items()},scheduler.batch_count,engine.independent_extra_bytes,engine.scheduler_extra_bytes
            a,b=run(4),run(8)
            self.assertEqual(a[:2],b[:2]);self.assertLess(b[2],a[2]);self.assertGreater(b[3],a[3]);self.assertGreater(b[4],a[4])
            print("4 rows:",a[2],"steps; 8 rows:",b[2],"steps")
if __name__=="__main__":unittest.main()
