import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from .elastic_async_decode import AsyncElasticGGUF,AsyncQuantCuda

class AsyncDecodeTest(unittest.TestCase):
    def test_pinned_buffers_and_double_slot_order(self):
        a=np.arange(32,dtype=np.uint8);g=Mock();g.quant_matvec.side_effect=lambda p,s,v,k,after_launch: (after_launch() if after_launch else None,np.array([p],np.float32))[1]
        e=AsyncElasticGGUF.__new__(AsyncElasticGGUF);e.enable_async=True;e._decode_active=True;e._prepared=None;e._borrowed_ref=None;e._next={"q":"k"};e.cfg=SimpleNamespace(shapes=lambda:{"q":(1,32),"k":(1,32)})
        e.manifest={"tensors":{"q":{"kind":"q4_0"},"k":{"kind":"q4_0"}}};e.gpu=g;e.device={"q":10};e.plan=SimpleNamespace(tiers={"q":"gpu","k":"disk"});e.borrow=True;e.pinned=[a.ctypes.data];e.direct_reader=SimpleNamespace(capacity=a.nbytes);e.future=Mock();e.future.done.return_value=True;e.queue=[("k",None)];e.stream_ptr=11;e.stream_ptr2=12;e.read_bytes=e.disk_reads=e.stream_ops=e.stream_bytes=e.gpu_ops=e.async_attempts=e.async_completed=e.async_bytes=0
        def load(key,**kwargs):self.assertEqual(key,"k");e.queue=[];return a
        e._load_encoded=Mock(side_effect=load)
        self.assertEqual(e.mv("q",np.ones(32))[0],10);self.assertEqual(e._prepared,("k",12));self.assertIsNone(e._borrowed_ref)
        self.assertEqual(e.mv("k",np.ones(32))[0],12);self.assertIsNone(e._prepared);g.upload_pinned_async.assert_called_once();g.upload_into.assert_not_called();e._load_encoded.assert_called_once();self.assertEqual(e.async_completed,1)
        e.queue=[("k",None)];e._load_encoded.reset_mock();g.upload_pinned_async.reset_mock();g.quant_matvec.reset_mock()
        self.assertEqual(list(e.batch_mv("q",np.ones((4,32)))[:,0]),[10]*4);self.assertEqual(e._prepared,("k",12));self.assertEqual(g.quant_matvec.call_count,4)
        self.assertTrue(all(call.kwargs["after_launch"] is None for call in g.quant_matvec.call_args_list[:3]));g.upload_pinned_async.assert_called_once()
        self.assertEqual(list(e.batch_mv("k",np.ones((4,32)))[:,0]),[12]*4);self.assertEqual(e.async_completed,2)
    def test_source_region_is_checked(self):
        a=np.zeros(32,dtype=np.uint8);g=AsyncQuantCuda.__new__(AsyncQuantCuda);g.alloc={11:32};g.views={};g.h2d=0;g.driver=Mock();g.driver.cuMemcpyHtoDAsync_v2.return_value=0;g.copy_stream=7
        with self.assertRaises(ValueError):g.upload_pinned_async(11,a,[(a.ctypes.data+1,a.ctypes.data+32)])
        g.upload_pinned_async(11,a,[(a.ctypes.data,a.ctypes.data+32)]);self.assertEqual(g.views[11],32);self.assertEqual(g.h2d,32)

    def test_two_slot_real_allocation_contract(self):
        from .quant import QuantEngine,quant_plan,single_prefill_reservation
        from .elastic_stream_plan import ElasticPlan
        class FakeGpu:
            def __init__(self):self.alloc={};self.calls=0
            def malloc(self,n):self.calls+=1;self.alloc[self.calls]=n;return self.calls
            def upload(self,a):return self.malloc(a.nbytes)
            def prepare_scratch(self,a,b):self.scratch=(self.malloc(a*4),self.malloc(b*4))
            def free(self,p):self.alloc.pop(p)
        class FixtureEngine(QuantEngine):
            def _open(self,root):return self.cfg,self.manifest
            def _load_encoded(self,key,**kwargs):return np.zeros(self.manifest['tensors'][key]['bytes'],np.uint8)
        cfg=SimpleNamespace(context=16,layers=1,width=32,ffn=64,vocab=32,heads=1,kv_heads=1,head_dim=32,kv_bytes=4096,shapes=lambda:{'embed':(32,32),'head':(32,32)})
        manifest={'tensors':{'embed':{'shape':(32,32),'bytes':576},'head':{'shape':(32,32),'bytes':576}}}
        e=FixtureEngine.__new__(FixtureEngine);e.cfg=cfg;e.manifest=manifest;stage=576;host=8*2**20;gpu_cap=4096
        plan=quant_plan(cfg,manifest,host,gpu_cap,staging=2*stage,extra_work=single_prefill_reservation(cfg,4));e._elastic_plan=ElasticPlan(stage,stage,2*stage,plan,0,0)
        gpu=FakeGpu();FixtureEngine.__init__(e,'.',ram_budget=host,gpu_budget=gpu_cap,gpu=gpu,stream_gpu=True)
        try:
            self.assertNotEqual(e.stream_ptr,e.stream_ptr2);self.assertEqual(gpu.alloc[e.stream_ptr],stage);self.assertEqual(gpu.alloc[e.stream_ptr2],stage);self.assertEqual(e.staging_bytes,2*stage)
        finally:e.close()
