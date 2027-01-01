"""Eight-row Q8 fused path shares a weight upload and four-row scratch."""
import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .q8_batch_gguf import Q8BatchGGUF
from .standalone import parser,validate_options
class Gpu:
    def __init__(self):self.uploads=0;self.groups=[]
    def upload_into(self,ptr,a):self.uploads+=1
    def quant_batch(self,ptr,shape,rows):self.groups.append(len(rows));return rows[:,:2].copy()
class TestWideQ8(unittest.TestCase):
    def test_eight_rows_one_weight_upload(self):
        e=Q8BatchGGUF.__new__(Q8BatchGGUF)
        e.batch_enabled=True;e.manifest={"tensors":{"a":{"kind":"q8_0"}}}
        e.cfg=SimpleNamespace(shapes=lambda:{"a":(2,32)});e.device={};e.ram={"a":np.zeros(68,dtype=np.uint8)};e.stream_ptr=123
        e.gpu=Gpu();e.gpu_ops=e.stream_ops=e.stream_bytes=e.batch_calls=0
        x=np.arange(256,dtype=np.float32).reshape(8,32)
        np.testing.assert_array_equal(e.batch_mv("a",x),x[:,:2])
        self.assertEqual(e.gpu.uploads,1);self.assertEqual(e.gpu.groups,[4,4]);self.assertEqual(e.batch_calls,2)
    def test_cli_wide_q8_and_denied_borrowed_disk(self):
        import sys
        if sys.platform!="win32":self.skipTest("CUDA runtime is Windows only")
        with tempfile.TemporaryDirectory() as td:
            model=Path(td)/"test.gguf";model.write_bytes(b"fixture")
            dll=Path(td)/"nvrtc64_fixture.dll";dll.write_bytes(b"fixture")
            args=["serve","--model",str(model),"--sha256","0"*64,"--ram-mib","2048","--gpu-mib","256","--nvrtc",str(dll),"--batch-prefill","--prefill-block","8","--q8-batch","--stream-gpu"]
            validate_options(parser().parse_args(args))
            validate_options(parser().parse_args(args+["--verified-stream-lookup","--adaptive-stream-lookup","--prefix-cache","--retain-generated-prefix"]))
            for extra in (["--direct","--prefetch","--borrow-disk"],["--tail-prefill-head"],["--prefill-block","4","--verified-stream-lookup"]):
                with self.assertRaises(ValueError):validate_options(parser().parse_args(args+extra))


    def test_exact_13b_borrowed_candidate_only(self):
        import sys
        if sys.platform!="win32":self.skipTest("CUDA runtime is Windows only")
        with tempfile.TemporaryDirectory() as td:
            model=Path(td)/"test.gguf";model.write_bytes(b"fixture")
            dll=Path(td)/"nvrtc64_fixture.dll";dll.write_bytes(b"fixture")
            sha="fad86df69188f5748f42d4e1b7f32f6bfb7291caf84803cf3e7c33b94bd3e1f3"
            flags=["serve","--model",str(model),"--sha256",sha,"--context","128","--ram-mib","5120","--gpu-mib","2560","--nvrtc",str(dll),"--batch-prefill","--prefill-block","8","--q8-batch","--stream-gpu","--direct","--prefetch","--borrow-disk"]
            validate_options(parser().parse_args(flags))
            for extra in (["--context","256"],["--ram-mib","5121"],["--gpu-mib","2304"],["--sha256","0"*64],["--prefix-cache"],["--verified-stream-lookup"]):
                with self.assertRaises(ValueError):validate_options(parser().parse_args(flags+extra))
