"""Neuraflux greedy-exact block verification and bounded adaptive lookup.
Independent implementation; a target's next known token is always the anchor.
No separate model, no future tokens, no quality claim for non-greedy decoding.
"""
from dataclasses import dataclass,field
import time
import hashlib
import numpy as np


def history_draft(history,limit,max_suffix=8,min_suffix=2):
    """Propose only from fully observed earlier token history."""
    if type(limit) is not int or limit<0:raise ValueError("draft limit")
    if not limit:return [],0
    history=list(history)
    for n in range(min(max_suffix,len(history)//2),min_suffix-1,-1):
        tail=history[-n:]
        boundary=len(history)-n
        for i in range(boundary-n,-1,-1):
            if history[i:i+n]==tail:
                proposed=history[i+n:min(boundary,i+n+limit)]
                if proposed:return proposed,n
    return [],0


@dataclass
class DecisionMemory:
    """Context-specific timings; no cross-artifact or cross-hardware transfer."""
    context_id:str
    exploration_budget:int=3
    observations:list=field(default_factory=list)
    def __post_init__(self):
        if not isinstance(self.context_id,str) or not self.context_id or type(self.exploration_budget) is not int or self.exploration_budget<0:raise ValueError("memory contract")
    def record(self,width,accepted,wall):
        if not 1<=accepted<=width<=4 or not np.isfinite(wall) or wall<=0:raise ValueError("invalid verification receipt")
        self.observations.append(dict(width=width,accepted=accepted,wall_s=float(wall)))
    def choose(self,max_width,witness):
        if max_width<2 or witness<2:return 1,"no_past_witness"
        rates={}
        for w in range(1,max_width+1):
            rows=[r for r in self.observations if r["width"]==w]
            if rows:rates[w]=sum(r["accepted"] for r in rows)/sum(r["wall_s"] for r in rows)
        # Exploration is explicit and bounded, not treated as learned gain.
        missing=[w for w in range(2,max_width+1) if w not in rates]
        if missing and self.exploration_budget:
            self.exploration_budget-=1
            return missing[0],"bounded_exploration"
        if 1 not in rates:return 1,"no_single_timing"
        best=max(rates,key=lambda w:(rates[w],-w))
        # Reserve a small practical margin for decision overhead and drift.
        return (best,"measured_accepted_rate") if best!=1 and rates[best]>=1.05*rates[1] else (1,"single_preferred")


def generate_greedy(engine,prompt,count,*,memory,proposer=history_draft,force_width=None,check=None,trace_logits=True):
    """Return exact greedy IDs/logits and decisions with realized accepted tokens.
    Verify a batch of anchor + at most 3 known-history proposals. Roll back at
    first disagreement; pending future KV slots are never read. Keep at least
    one output token unprocessed at completion just like ordinary generate().
    """
    if not prompt or type(count) is not int or count<1 or len(prompt)+count-1>engine.cfg.context:
        raise ValueError("invalid request")
    if force_width not in (None,1,2,3,4):raise ValueError("invalid fixed width")
    if check is None:check=lambda:None
    check();engine.reset();begin=time.perf_counter()
    for i in range(0,len(prompt),4):
        check();current=engine.batch_step(prompt[i:i+4])[-1];check()
    prefill=time.perf_counter()-begin
    ids=[];logits=[];decisions=[];history=list(prompt);digest=hashlib.sha256()
    def emit(values):
        for v in values:
            digest.update(v.tobytes())
            if trace_logits:logits.append(v)
    calls=0
    while len(ids)<count:
        check();anchor=int(current.argmax())
        remaining=count-len(ids)
        if remaining==1:
            ids.append(anchor);emit([current.copy()]);break
        start=time.perf_counter()
        proposal,witness=proposer(history+[anchor],min(3,remaining-2))
        if any(type(t) is not int or not 0<=t<engine.cfg.vocab for t in proposal) or len(proposal)>min(3,remaining-2):
            raise ValueError("invalid draft proposals")
        width,reason=memory.choose(1+len(proposal),witness) if force_width is None else (min(force_width,1+len(proposal)),"fixed")
        draft=proposal[:width-1]
        decision=dict(before_pos=engine.pos,anchor=anchor,proposal=list(draft),width=width,reason=reason,witness=witness)
        pos=engine.pos
        if width==1:
            nxt=engine.step(anchor);accepted=[anchor];accepted_logits=[current.copy()]
        else:
            verified=engine.batch_step([anchor]+draft)
            accepted=[anchor];accepted_logits=[current.copy()]
            for j,t in enumerate(draft):
                if int(verified[j].argmax())!=t:break
                accepted.append(t);accepted_logits.append(verified[j].copy())
            engine.rewind(pos+len(accepted))
            nxt=verified[len(accepted)-1].copy()
        check();calls+=1
        elapsed=time.perf_counter()-start
        memory.record(width,len(accepted),elapsed)
        decision.update(accepted=len(accepted),wall_s=elapsed)
        decisions.append(decision)
        ids.extend(accepted);emit(accepted_logits);history.extend(accepted);current=nxt
    return dict(tokens=ids,logits=np.array(logits) if trace_logits else None,logits_sha256=digest.hexdigest(),target_calls=calls,decisions=decisions,
        prefill_s=prefill,total_s=time.perf_counter()-begin)

