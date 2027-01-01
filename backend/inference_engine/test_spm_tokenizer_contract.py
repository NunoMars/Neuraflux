import unittest
from inference_engine.spm_tokenizer import SpmTokenizer
class TokenizerContract(unittest.TestCase):
    def make(self,eos_type=1,eos_id=2):
        pieces=["<unk>","<s>","<|im_end|>","\u2581"]+[f"<0x{i:02X}>" for i in range(256)]
        def array(elem,v):return dict(element_type=elem,count=len(v),values=v)
        return {"tokenizer.ggml."+k:v for k,v in {"model":"llama","pre":"default","tokens":array(8,pieces),"scores":array(6,[0.]*260),"token_type":array(5,[2,3,eos_type,1]+[6]*256),"bos_token_id":1,"eos_token_id":eos_id,"unknown_token_id":0,"add_bos_token":False,"add_eos_token":False}.items()}
    def test_explicit_normal_eos(self):
        t=SpmTokenizer(self.make())
        ids=t.encode("hello",add_eos=True)
        self.assertEqual(ids[-1],2);self.assertEqual(t.decode(ids,strip_prefix=True),"hello")
    def test_missing_unknown_only_in_unambiguous_legacy_vocab(self):
        m=self.make();m.pop("tokenizer.ggml.unknown_token_id")
        self.assertEqual(SpmTokenizer(m).unknown,0)
        m["tokenizer.ggml.token_type"]["values"][3]=2
        with self.assertRaises(ValueError):SpmTokenizer(m)
    def test_bad_eos_contract(self):
        for m in (self.make(6),self.make(eos_id=0),self.make(eos_id=1)):
            with self.assertRaises(ValueError):SpmTokenizer(m)
if __name__=="__main__":unittest.main()
