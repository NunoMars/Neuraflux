"""Conservative token-piece bridge for verified cross-model drafting.

Same vocabulary size is not identity. A draft can only propose target token
IDs that share an unambiguous exact piece and token type. A proposal remains
untrusted and must be verified by the target. No text decoding/re-tokenization
or substitution of unknown IDs is performed.
"""
from dataclasses import dataclass
from collections import Counter
from .gguf import parse


@dataclass(frozen=True)
class DraftVocabulary:
    target_to_draft: tuple
    draft_to_target: tuple

    @classmethod
    def from_metadata(cls, target, draft):
        def keys(m):
            tokens=m['tokenizer.ggml.tokens']['values']
            types=m['tokenizer.ggml.token_type']['values']
            if not tokens or len(tokens)!=len(types) or len(tokens)>131072:
                raise ValueError('invalid tokenizer geometry')
            if any(type(s) is not str for s in tokens) or any(type(t) is not int for t in types):
                raise ValueError('invalid tokenizer values')
            roles={}
            for role in ('bos','eos','unknown'):
                value=m.get(f'tokenizer.ggml.{role}_token_id')
                if value is not None:
                    if type(value) is not int or not 0<=value<len(tokens):raise ValueError('invalid special token ID')
                    roles.setdefault(value,[]).append(role)
            # Include semantic role: a coincidentally identical special piece is
            # not a safe mapping when its role differs across artifacts.
            return [(s,t,tuple(roles.get(i,()))) for i,(s,t) in enumerate(zip(tokens,types))]
        if not isinstance(target.get('tokenizer.ggml.model'),str) or not target['tokenizer.ggml.model'] or target['tokenizer.ggml.model']!=draft.get('tokenizer.ggml.model'):
            raise ValueError('different tokenizer families')
        a,b=keys(target),keys(draft);ac,bc=Counter(a),Counter(b)
        am={k:i for i,k in enumerate(a) if ac[k]==1}
        bm={k:i for i,k in enumerate(b) if bc[k]==1}
        return cls(tuple(bm.get(k) if ac[k]==1 else None for k in a),
                   tuple(am.get(k) if bc[k]==1 else None for k in b))

    @classmethod
    def from_gguf(cls,target,draft):
        return cls.from_metadata(parse(target,include_tokenizer=True)['metadata'],
                                 parse(draft,include_tokenizer=True)['metadata'])

    @property
    def coverage(self):
        return sum(i is not None for i in self.target_to_draft)/len(self.target_to_draft)

    def encode_target_prefix(self, ids):
        """All-or-nothing target history mapping; never skip missing pieces."""
        out=[]
        for i in ids:
            if type(i) is not int or not 0<=i<len(self.target_to_draft):raise ValueError('target token ID')
            v=self.target_to_draft[i]
            if v is None:return None
            out.append(v)
        return out

    def map_draft_prefix(self, ids, cap):
        """Only contiguous mappable draft prefix, bounded by the verifier."""
        if type(cap) is not int or not 0<=cap<=7:raise ValueError('draft cap')
        out=[]
        for i in ids:
            if len(out)==cap:break
            if type(i) is not int or not 0<=i<len(self.draft_to_target):raise ValueError('draft token ID')
            v=self.draft_to_target[i]
            if v is None:break
            out.append(v)
        return out


def confident_draft_prefix(ids, probabilities, *, minimum=.60, cap=3):
    """Use only attested pre-sampling log probabilities in matching ID order.

    A greedy post-sampling probability of 1 is not confidence. Missing or
    inconsistent scores abstain instead of widening the verification batch.
    """
    import math
    if not isinstance(ids,list) or not isinstance(probabilities,list) or type(cap) is not int or not 0<=cap<=7 or not 0<minimum<=1:
        raise ValueError('confidence contract')
    out=[]
    for i,rec in zip(ids[:cap],probabilities):
        if type(i) is not int or not isinstance(rec,dict) or rec.get('id')!=i:break
        lp=rec.get('logprob')
        if type(lp) not in (int,float) or not math.isfinite(lp) or lp>0 or lp<math.log(minimum):break
        out.append(i)
    return out
