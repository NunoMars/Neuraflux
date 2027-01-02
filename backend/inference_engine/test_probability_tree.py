import unittest
from .probability_tree import build_probability_tree
class ProbabilityTreeTest(unittest.TestCase):
    def test_seed_only_once_and_shared_parent_order(self):
        calls=[]
        def fetch(hist,n,top):
            calls.append((hist,n));tokens=[(sum(hist)+i)%16 for i in range(n)]
            return dict(tokens=tokens, completion_probabilities=[dict(id=t,logprob=-.01,top_logprobs=[dict(id=(t+1)%16,logprob=-2)]) for t in tokens])
        nodes,stats=build_probability_tree(fetch,[1,2],budget=15)
        self.assertEqual(len(nodes),15);self.assertEqual(stats['calls'],len(calls))
        self.assertEqual(calls[0],([1,2],8));self.assertLess(len(calls),15)
        self.assertTrue(all(0<=p<i for i,(p,t) in enumerate(nodes,1)))
        self.assertEqual(len(set(nodes)),15)
    def test_bad_nonfinite_probability(self):
        def fetch(hist,n,top):return dict(tokens=[1],completion_probabilities=[dict(id=1,logprob=float('nan'))])
        with self.assertRaises(ValueError):build_probability_tree(fetch,[1])
    def test_one_rollout_budget(self):
        calls=[]
        def fetch(hist,n,top):
            calls.append(n);tokens=list(range(1,n+1))
            return dict(tokens=tokens,completion_probabilities=[dict(id=t,logprob=-.7,top_logprobs=[dict(id=t+30,logprob=-.9)]) for t in tokens])
        nodes,stats=build_probability_tree(fetch,[1,2],budget=7,max_calls=1)
        self.assertEqual(len(calls),1);self.assertEqual(stats['calls'],1)
        self.assertEqual(len(nodes),7)
        self.assertTrue(any(t>30 for _,t in nodes))
