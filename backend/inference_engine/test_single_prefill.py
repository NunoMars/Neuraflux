import tempfile,unittest
from pathlib import Path
from .standalone import LocalEngine,parser,validate_options,available_ram,MIB
from .test_standalone import make_gguf
class SinglePrefill(unittest.TestCase):
    def test_exact_width_and_same_session_reuse(self):
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/"base.gguf";sha=make_gguf(model,yi_chat=True)
            def run(block):
                args=parser().parse_args(["serve","--model",str(model),"--sha256",sha,"--context","128","--ram-mib","32","--batch-prefill","--prefix-cache","--prefill-block",str(block)])
                validate_options(args)
                with LocalEngine(args) as runtime:
                    q={"tokens":list(range(1,22)),"max_new_tokens":4}
                    ans=runtime.generate(q)
                    runtime.generate(q,cache_session="a"*32)
                    next_={"tokens":list(range(1,22))+[23],"max_new_tokens":2}
                    warm=runtime.generate(next_,cache_session="a"*32);cold=runtime.generate(next_)
                    self.assertGreater(warm["prefix_cache_tokens"],0);self.assertEqual(warm["prefix_cache_tokens"]%block,0)
                    self.assertEqual(warm["logits_sha256"],cold["logits_sha256"]);self.assertEqual(warm["tokens"],cold["tokens"])
                    self.assertLess(warm["prefill_calls"],cold["prefill_calls"])
                    return ans
            a,b=run(4),run(8)
            self.assertEqual(a["tokens"],b["tokens"]);self.assertEqual(a["logits_sha256"],b["logits_sha256"])
            self.assertEqual(a["prefill_calls"],6);self.assertEqual(b["prefill_calls"],3)
            self.assertGreater(b["placement"]["host_working_upper"],a["placement"]["host_working_upper"])
    def test_retained_generated_blocks_exact_and_session_isolation(self):
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/"base.gguf";sha=make_gguf(model,yi_chat=True)
            args=parser().parse_args(["serve","--model",str(model),"--sha256",sha,"--context","128","--ram-mib","32","--batch-prefill","--prefix-cache","--retain-generated-prefix","--prefill-block","8"])
            validate_options(args)
            with LocalEngine(args) as runtime:
                prompt=list(range(1,9));first=runtime.generate({"tokens":prompt,"max_new_tokens":10},cache_session="a"*32)
                next_={"tokens":prompt+first["tokens"]+[23,24],"max_new_tokens":4}
                warm=runtime.generate(next_,cache_session="a"*32);cold=runtime.generate(next_)
                self.assertEqual(warm["prefix_cache_tokens"],16)
                self.assertEqual(warm["prefix_cache_generated_tokens"],8)
                self.assertEqual(warm["tokens"],cold["tokens"]);self.assertEqual(warm["logits_sha256"],cold["logits_sha256"])
                runtime.generate({"tokens":prompt,"max_new_tokens":10},cache_session="a"*32)
                cross=runtime.generate(next_,cache_session="b"*32)
                self.assertEqual(cross["prefix_cache_tokens"],0);self.assertEqual(cross["logits_sha256"],cold["logits_sha256"])
                runtime.generate({"tokens":prompt,"max_new_tokens":10},cache_session="a"*32)
                altered=dict(next_,tokens=prompt+[int((first["tokens"][0]+1)%runtime.engine.cfg.vocab)]+first["tokens"][1:]+[23,24])
                changed=runtime.generate(altered,cache_session="a"*32)
                self.assertEqual(changed["prefix_cache_tokens"],8);self.assertEqual(changed["prefix_cache_generated_tokens"],0)



class AutomaticRetainedPrefixTests(unittest.TestCase):
    def test_exact_four_row_whitelist_and_reserves(self):
        from dataclasses import replace
        from unittest.mock import patch
        from .auto_profile import AutoProfile, automatic_retained_prefix, _RETAIN_FOUR
        for digest, ram in _RETAIN_FOUR.items():
            profile=AutoProfile(512,ram,1792,"fixture","hybrid",120,"fixture",("pin","pin"))
            with patch("inference_engine.auto_profile.sys.platform","win32"):
                self.assertTrue(automatic_retained_prefix(profile,digest))
                self.assertFalse(automatic_retained_prefix(profile,"0"*64))
                self.assertFalse(automatic_retained_prefix(profile,digest,manual=True))
                self.assertFalse(automatic_retained_prefix(replace(profile,ram_mib=ram-1),digest))
                self.assertFalse(automatic_retained_prefix(replace(profile,gpu_mib=1791),digest))
                self.assertFalse(automatic_retained_prefix(replace(profile,nvrtc_pins=None),digest))
                self.assertFalse(automatic_retained_prefix(replace(profile,adapter=("path","sha",1)),digest))
                self.assertTrue(automatic_retained_prefix(replace(profile,prefill_block=8),"0"*64))
            with patch("inference_engine.auto_profile.sys.platform","linux"):
                self.assertFalse(automatic_retained_prefix(profile,digest))

class VerifiedResidentRouteTests(unittest.TestCase):
    def test_select_known_artifact_only_with_headroom(self):
        from dataclasses import replace
        from unittest.mock import patch
        from .auto_profile import AutoProfile,select_verified_resident,automatic_retained_prefix,_RESIDENT_SHA
        p=AutoProfile(512,3072,2560,"fixture","hybrid",120,"fixture",("pin","pin"),prefill_block=8,adaptive_stream_lookup=True)
        digest=sorted(_RESIDENT_SHA)[0]
        with patch("inference_engine.auto_profile.sys.platform","win32"),patch("inference_engine.auto_profile.probe_gpu",return_value=(3962,"NVIDIA GeForce RTX 2050")),patch("inference_engine.auto_profile.available_ram",return_value=8192*MIB),patch("inference_engine.auto_profile.parse",return_value={}),patch("inference_engine.gguf_direct.describe_header",return_value=(None,{})),patch("inference_engine.standalone.placement_for",return_value={}) as place:
            q=select_verified_resident(p,"fixture",digest);self.assertEqual(q.backend,"bundle-graph");self.assertFalse(q.adaptive_stream_lookup);self.assertTrue(automatic_retained_prefix(q,digest));self.assertFalse(automatic_retained_prefix(q,digest,manual=True));self.assertEqual(q.prefill_block,4)
            self.assertIs(select_verified_resident(p,"fixture","0"*64),p)
            low=replace(p,gpu_mib=2304);self.assertIs(select_verified_resident(low,"fixture",digest),low)
            place.side_effect=MemoryError();self.assertIs(select_verified_resident(p,"fixture",digest),p)
        with patch("inference_engine.auto_profile.sys.platform","linux"):
            self.assertIs(select_verified_resident(p,"fixture",digest),p)

if __name__=="__main__":unittest.main()
