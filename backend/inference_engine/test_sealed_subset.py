import unittest
from .dual_nvme_gguf import stripe_selection,select_sealed_subset
class SealedSubsetTests(unittest.TestCase):
    def setUp(self):
        self.m={'tensors': {k:{'bytes':n*1024**2,'kind':'q8_0','shape':[1024,32768],'offset':i*128*1024**2} for i,(k,n) in enumerate((('a',64),('b',48),('c',32)))}}
        self.old={k:'disk' for k in self.m['tensors']};self.full,_=stripe_selection(self.m,self.old,3*2**30)
        for v in self.full.values():v['sha256']='a'*64
    def test_subset_retains_sealed_offsets(self):
        new={'a':'ram','b':'disk','c':'disk'};got,n=select_sealed_subset(self.m,new,3*2**30,self.full)
        self.assertEqual(list(got),['b','c']);self.assertEqual(got['b']['offset'],self.full['b']['offset']);self.assertEqual(n,40*1024**2)
    def test_mismatch_refused(self):
        new={'a':'ram','b':'disk','c':'disk'};bad=dict(self.full);bad.pop('b')
        with self.assertRaises(ValueError):select_sealed_subset(self.m,new,3*2**30,bad)
        bad=dict(self.full);bad['b']=dict(bad['b'],cut=0)
        with self.assertRaises(ValueError):select_sealed_subset(self.m,new,3*2**30,bad)
