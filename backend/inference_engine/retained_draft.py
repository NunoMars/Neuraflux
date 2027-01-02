"""Request-local draft retention with explicit confidence-bound proposal length.
Returned proposals are untrusted; only the target may emit a token.
"""
import math
class RetainedDraft:
    def __init__(self,fetch,*,lookahead=7,min_logprob=-1.0,adaptive=False):
        if type(lookahead) is not int or not 1<=lookahead<=15 or not math.isfinite(min_logprob) or min_logprob>0:
            raise ValueError('draft policy')
        if type(adaptive) is not bool:raise ValueError('adaptive draft policy')
        self.fetch=fetch;self.lookahead=lookahead;self.min_logprob=min_logprob;self.adaptive=adaptive
        self.origin=();self.pending=();self.logp=();self.fetches=0;self.reuses=0;self.wasted=0
    def __call__(self,history,limit):
        if type(limit) is not int or not 0<=limit<=15:raise ValueError('draft limit')
        if not limit:return [],0
        history=tuple(history);n=len(history)-len(self.origin)
        if self.pending and 0<=n<len(self.pending) and history==self.origin+self.pending[:n] and (not self.adaptive or len(self.pending)-n>=limit):
            self.reuses+=1;tokens=self.pending[n:];lp=self.logp[n:]
        else:
            if self.pending:self.wasted+=1
            requested=min(self.lookahead,max(3,2*limit+1)) if self.adaptive else self.lookahead
            got,prob=self.fetch(list(history),requested)
            tokens=tuple(got);lp=tuple(prob)
            if len(tokens)!=len(lp) or len(tokens)>requested or any(type(t) is not int for t in tokens) or any(not math.isfinite(x) or x>0 for x in lp):raise ValueError('draft receipt')
            self.origin=history;self.pending=tokens;self.logp=lp;self.fetches+=1
        if not tokens:return [],0
        # One proposed token remains possible even for uncertain drafts; stop
        # growing the verification width at the first uncertain continuation.
        n=1
        if lp[0]>=self.min_logprob:
            while n<min(limit,len(tokens)) and lp[n]>=self.min_logprob:n+=1
        return list(tokens[:min(limit,n)]),2
