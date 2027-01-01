"""Tail-only prompt projection keeps the output and KV contract, never affects decoding."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .standalone import LocalEngine,parser,validate_options,available_ram,MIB
from .test_standalone import make_gguf
from .gguf_direct import GGUFEngine

class TailPrefill(unittest.TestCase):
    def test_exact_outputs_cache_and_head_rows(self):
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as d:
            for quant in ("q4_0","q8_0"):
                m=Path(d)/f"{quant}.gguf";sha=make_gguf(m,yi_chat=True,quant_kind=quant)
                for block in (4,8):
                    options=["serve","--model",str(m),"--sha256",sha,"--context","128","--ram-mib","32","--batch-prefill","--prefix-cache","--retain-generated-prefix","--prefill-block",str(block)]
                    def run(tail):
                        args=parser().parse_args(options+(["--tail-prefill-head"] if tail else []));validate_options(args)
                        with LocalEngine(args) as runtime:
                            rows=[];original=runtime.engine.batch_mv
                            def tracked(key,values):
                                if key=="head":rows.append(len(values))
                                return original(key,values)
                            with patch.object(runtime.engine,"batch_mv",side_effect=tracked):
                                q={"tokens":list(range(1,22)),"max_new_tokens":4}
                                first=runtime.generate(q,cache_session="a"*32)
                                first_kv=runtime.engine.kv[:,:,:runtime.engine.pos].copy()
                                follow={"tokens":q["tokens"]+first["tokens"]+[23],"max_new_tokens":3}
                                warm=runtime.generate(follow,cache_session="a"*32)
                                warm_kv=runtime.engine.kv[:,:,:runtime.engine.pos].copy()
                                cold=runtime.generate(follow)
                                self.assertEqual(warm["logits_sha256"],cold["logits_sha256"])
                                self.assertEqual(warm["tokens"],cold["tokens"])
                            return first,warm,cold,first_kv,warm_kv,rows
                    a,b=run(False),run(True)
                    for x,y in zip(a[:3],b[:3]):
                        self.assertEqual(x["logits_sha256"],y["logits_sha256"])
                        self.assertEqual(x["tokens"],y["tokens"])
                        self.assertEqual(x["prefix_cache_tokens"],y["prefix_cache_tokens"])
                    self.assertTrue(np.array_equal(a[3],b[3]));self.assertTrue(np.array_equal(a[4],b[4]))
                    self.assertEqual(b[0]["prefill_head_skipped_blocks"],b[0]["prefill_calls"]-1)
                    self.assertEqual(sum(b[5]),3) # exactly one final projection for each request
                    self.assertGreater(sum(a[5]),sum(b[5]))
                    self.assertEqual(a[0]["placement"],b[0]["placement"])
    def test_disk_queue_skips_only_output(self):
        e=GGUFEngine.__new__(GGUFEngine);e.executor=object();e.queue=[];e.future=None
        e.disk_sequence=["embed","b0.q","b0.ffn_norm","norm","head"]
        with patch.object(e,"_schedule") as start:
            e._batch_queue([4,5],skip_head=True)
            self.assertEqual(e.queue,[("embed",4),("embed",5),("b0.q",None),("b0.ffn_norm",None)])
            start.assert_called_once()
            e.queue=[]
            e._batch_queue([6],skip_head=False)
            self.assertEqual(e.queue[-2:],[("norm",None),("head",None)])
    def test_real_windows_direct_prefetch_head_on_disk(self):
        import sys
        from .runtime import Config
        if sys.platform!="win32":self.skipTest("native direct reader is Windows-only")
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/"direct.gguf"
            sha=make_gguf(model,config=Config(4096,128,1,4,2,256,64))
            options=["serve","--model",str(model),"--sha256",sha,"--context","64","--ram-mib","4","--batch-prefill","--direct","--prefetch"]
            args=parser().parse_args(options);validate_options(args)
            with LocalEngine(args) as runtime:
                self.assertEqual(runtime.engine.plan.tiers["head"],"disk")
                q={"tokens":list(range(1,14)),"max_new_tokens":3}
                a=runtime.generate(q)
                args.tail_prefill_head=True
                b=runtime.generate(q)
                self.assertEqual(a["tokens"],b["tokens"])
                self.assertEqual(a["logits_sha256"],b["logits_sha256"])
                self.assertEqual(b["prefill_head_skipped_blocks"],3)
                self.assertLess(b["uncached_read_bytes"],a["uncached_read_bytes"])
                self.assertFalse(runtime.engine.queue);self.assertIsNone(runtime.engine.future)
    def test_incompatible_modes_denied(self):
        base=["--model","fixture.gguf","--sha256","0"*64,"--ram-mib","32","--tail-prefill-head"]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fixture.gguf";p.write_bytes(b"fixture");base[1]=str(p)
            for cmd,extra in (("serve",[]),("serve",["--batch-prefill","--lookup"]),("serve",["--batch-prefill","--q8-batch"]),("serve-batch",["--batch-prefill"])):
                args=parser().parse_args([cmd,*base,*extra])
                with self.assertRaises(ValueError):validate_options(args)
