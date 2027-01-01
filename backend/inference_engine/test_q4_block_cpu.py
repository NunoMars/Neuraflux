import tempfile,unittest
from pathlib import Path
import numpy as np
from .quant import encode,matvec
from .q4_block_cpu import q4_matvec_block
from .standalone import LocalEngine,parser,validate_options,available_ram,MIB
from .test_standalone import make_gguf
class Q4BlockCPU(unittest.TestCase):
    def test_partial_tile_and_signed_nibbles(self):
        r=np.random.default_rng(42);shape=(135,96);a=encode(r.standard_normal(shape,dtype=np.float32),"q4_0");x=r.standard_normal(shape[1],dtype=np.float32)
        np.testing.assert_allclose(q4_matvec_block(a,shape,x),matvec(a,"q4_0",shape,x),rtol=2e-4,atol=2e-5)
        a[0,0,:2]=[0,126]
        with self.assertRaises(ValueError):q4_matvec_block(a,shape,x)
    def test_fixture_flag_and_actual_ops(self):
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"test.gguf";sha=make_gguf(p,quant_kind="q4_0")
            def run(extra):
                opts=["serve","--model",str(p),"--sha256",sha,"--context","16","--ram-mib","16","--batch-prefill"]+extra
                args=parser().parse_args(opts);validate_options(args)
                with LocalEngine(args) as runtime:return runtime.generate({"tokens":[1,2,7],"max_new_tokens":4})
            a=run([]);b=run(["--cpu-q4-block"])
            self.assertEqual(a["tokens"],b["tokens"]);self.assertEqual(a["cpu_q4_block_ops"],0);self.assertGreater(b["cpu_q4_block_ops"],0)
            self.assertEqual(a["placement"],b["placement"])
            with self.assertRaises(ValueError):run(["--cpu-q4-block","--verified-stream-lookup"])
if __name__=="__main__":unittest.main()
