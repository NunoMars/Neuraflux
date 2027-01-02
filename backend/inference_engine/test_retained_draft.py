import unittest
from .retained_draft import RetainedDraft
class RetainedDraftTests(unittest.TestCase):
    def test_exact_history_reuse_and_invalidation(self):
        calls=[]
        def fetch(h,n):calls.append(h);return [3,4,5,6],[-.1,-.2,-1.2,-.1]
        d=RetainedDraft(fetch,lookahead=4)
        self.assertEqual(d([1,2],3),([3,4],2))
        self.assertEqual(d([1,2,3],3),([4],2))
        self.assertEqual(len(calls),1)
        self.assertEqual(d([1,2,3,9],3),([3,4],2))
        self.assertEqual(len(calls),2);self.assertEqual(d.reuses,1)
    def test_validation(self):
        d=RetainedDraft(lambda h,n:([3],[float('nan')]))
        with self.assertRaises(ValueError):d([1],2)
        self.assertEqual(d([1],0),([],0))
    def test_adaptive_ramps_only_from_verified_limit(self):
        widths=[]
        def fetch(h,n):widths.append(n);return list(range(10,10+n)),[-.1]*n
        d=RetainedDraft(fetch,lookahead=15,adaptive=True)
        first,_=d([1,2],3);self.assertEqual(widths,[7]);self.assertEqual(len(first),3)
        second,_=d([1,2]+first,7);self.assertEqual(widths,[7,15]);self.assertEqual(len(second),7)
        third,_=d([1,2]+first+second,15);self.assertEqual(widths,[7,15,15]);self.assertEqual(len(third),15)
