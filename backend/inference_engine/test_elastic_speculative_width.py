"""Exact greedy output despite larger verified blocks and bounded recovery."""
import unittest
from .test_verified_stream_lookup import Toy,logits
from .speculative import decode_verified_stream

class ElasticVerificationTest(unittest.TestCase):
    def test_width16_requires_prior_acceptance_and_budget(self):
        e=Toy();e.single_prefill_rows=16
        propose=lambda h,n: ([(h[-1]+i+1)%32 for i in range(n)],2)
        result=decode_verified_stream(e,logits(10),[1]*8,31,proposer=propose,adaptive_width=True,max_verification_width=16)
        ref=Toy();baseline=decode_verified_stream(ref,logits(10),[1]*8,31,proposer=lambda h,n:([],0))
        self.assertEqual(result['tokens'],baseline['tokens']);self.assertEqual(result['logits_sha256'],baseline['logits_sha256']);self.assertEqual(result['largest_width'],16)
        self.assertEqual([len(x[1]) for x in e.events if x[0]=='batch'][:3],[4,8,16]);self.assertEqual(e.pos,ref.pos)
        with self.assertRaises(ValueError):decode_verified_stream(Toy(),logits(10),[1]*8,8,adaptive_width=True,max_verification_width=16)
    def test_retry_cooldown_preserves_exactness(self):
        e=Toy();calls=[]
        def proposer(h,n):
            calls.append(h[-1]);return ([30]*n if len(calls)==1 else [(h[-1]+i+1)%32 for i in range(n)]),2
        result=decode_verified_stream(e,logits(10),[1]*8,16,proposer=proposer,retry_budget=1,retry_cooldown=2)
        self.assertEqual(calls[:2],[10,12]);self.assertGreater(result['extra_accepted'],0);self.assertEqual(result['tokens'],list(range(10,26)))
        always=Toy();out=decode_verified_stream(always,logits(10),[1]*8,16,proposer=lambda h,n:([30]*n,2),retry_budget=2,retry_cooldown=2)
        self.assertEqual(out['verification_calls'],3);self.assertEqual(out['tokens'],list(range(10,26)))
    def test_explicit_initial_width_exact_and_bounded(self):
        e=Toy();e.single_prefill_rows=16
        p=lambda h,n: ([(h[-1]+i+1)%32 for i in range(n)],2)
        z=decode_verified_stream(e,logits(10),[1]*8,31,proposer=p,adaptive_width=True,max_verification_width=16,initial_verification_width=8)
        base=Toy();r=decode_verified_stream(base,logits(10),[1]*8,31,proposer=lambda h,n:([],0))
        self.assertEqual(z['logits_sha256'],r['logits_sha256']);self.assertEqual(z['tokens'],r['tokens'])
        self.assertEqual([len(x[1]) for x in e.events if x[0]=='batch'][0],8)
        with self.assertRaises(ValueError):decode_verified_stream(Toy(),logits(10),[1]*8,8,initial_verification_width=8)
