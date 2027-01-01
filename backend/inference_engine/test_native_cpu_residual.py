
"""Tests for explicitly experimental Q8 residual correction."""
import os,unittest
from pathlib import Path
import numpy as np
from .native_cpu_q8 import reconstruct_q8_activation,corrected_native,CPULibrary,GGMLBorrowedMatvec
from .quant import encode,decode

class ResidualTests(unittest.TestCase):
    def test_zero_and_geometry(self):
        for shape in ((1024,),(8,1024)):
            np.testing.assert_array_equal(reconstruct_q8_activation(np.zeros(shape,np.float32)),np.zeros(shape,np.float32))
        for x in (np.zeros(31),np.array([np.nan]*32),np.zeros((2,2,32))):
            with self.assertRaises(ValueError):reconstruct_q8_activation(x)

    @unittest.skipUnless(os.name=="nt" and os.environ.get("NEURAFLUX_TEST_CPU_RUNTIME"),"verified runtime required")
    def test_native_residual_on_nonconstant_inputs(self):
        lib=CPULibrary(os.environ["NEURAFLUX_TEST_CPU_RUNTIME"])
        rng=np.random.default_rng(42); shape=(128,1024)
        src=encode(rng.normal(size=shape).astype(np.float32),"q8_0")
        raw=np.empty(src.nbytes+64,np.uint8);a=raw[(-raw.ctypes.data)%32:][:src.nbytes].reshape(src.shape);a[:]=src
        a.flags.writeable=False
        w=decode(a,"q8_0").astype(np.float64)
        try:
            for n in (1,8):
                x=rng.normal(size=(n,shape[1])).astype(np.float32);x=x[0] if n==1 else x
                graph=GGMLBorrowedMatvec(a,shape,np.zeros_like(x),lib)
                try:
                    ref=x.astype(np.float64)@w.T
                    naive=graph.compute(x); corrected=corrected_native(graph,x)
                    self.assertLess(np.linalg.norm(corrected-ref),.1*np.linalg.norm(naive-ref))
                    np.testing.assert_array_equal(corrected,corrected_native(graph,x))
                finally:graph.close()
        finally:lib.close()

