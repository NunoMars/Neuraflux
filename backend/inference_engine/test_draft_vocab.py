import unittest
from .draft_vocab import DraftVocabulary

def meta(tokens,types=None,**roles):
    return {'tokenizer.ggml.model':'llama','tokenizer.ggml.tokens':{'values':tokens},'tokenizer.ggml.token_type':{'values':types or [1]*len(tokens)},**{f'tokenizer.ggml.{k}_token_id':v for k,v in roles.items()}}

class DraftVocabularyTest(unittest.TestCase):
    def test_permutation_and_missing_piece(self):
        a=meta(['<s>','a','b','missing'],bos=0);b=meta(['b','<s>','a','other'],bos=1)
        v=DraftVocabulary.from_metadata(a,b)
        self.assertEqual(v.target_to_draft,(1,2,0,None));self.assertEqual(v.coverage,.75)
        self.assertEqual(v.encode_target_prefix([0,2,1]),[1,0,2])
        self.assertIsNone(v.encode_target_prefix([0,3,1]))
        self.assertEqual(v.map_draft_prefix([2,0,3,1],7),[1,2])
    def test_ambiguity_types_and_special_roles_fail_closed(self):
        a=meta(['x','dup','dup','special'],[1,1,1,3],bos=3)
        b=meta(['x','dup','special'],[2,1,3],eos=2)
        v=DraftVocabulary.from_metadata(a,b)
        self.assertEqual(v.target_to_draft,(None,None,None,None))
        with self.assertRaises(ValueError):v.map_draft_prefix([9],1)
        with self.assertRaises(ValueError):v.encode_target_prefix([-1])
        with self.assertRaises(ValueError):v.map_draft_prefix([0],8)
    def test_equal_vocab_size_not_identity(self):
        v=DraftVocabulary.from_metadata(meta(['a','b']),meta(['b','a']))
        self.assertEqual(v.target_to_draft,(1,0));self.assertEqual(v.draft_to_target,(1,0))

    def test_confidence_fails_closed_for_wrong_ids_and_post_sampling(self):
        from .draft_vocab import confident_draft_prefix
        self.assertEqual(confident_draft_prefix([1,2,3],[{'id':1,'logprob':-.1},{'id':2,'logprob':-1.0},{'id':3,'logprob':-.1}]),[1])
        self.assertEqual(confident_draft_prefix([1],[{'id':1,'prob':1.0}]),[])
        self.assertEqual(confident_draft_prefix([1],[{'id':2,'logprob':-.1}]),[])
        self.assertEqual(confident_draft_prefix([1],[{'id':1,'logprob':float('nan')}]),[])
