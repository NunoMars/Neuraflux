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


class HistoryFirstDraft:
    """Request-local sources: prefer cheap history; never silence one because
    the other missed. A failed verification disables only that source.
    No speculative prediction is trusted without target verification.
    """
    def __init__(self,native,history=history_draft):
        self.sources={"history":history,"native":native}
        self.disabled=set();self.active=None
        self.stats={name:{"attempts":0,"accepted":0,"misses":0} for name in self.sources}
    def __call__(self,history,limit):
        self.active=None
        for name,source in self.sources.items():
            if name in self.disabled:continue
            draft,witness=source(history,limit)
            if draft and witness>=2:
                self.active=name;self.stats[name]["attempts"]+=1
                return draft,witness
        return [],0
    def feedback(self,matched):
        if self.active is None:raise RuntimeError("no active draft source")
        stats=self.stats[self.active];stats["accepted"]+=matched
        if not matched:
            stats["misses"]+=1;self.disabled.add(self.active)
        self.active=None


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


def decode_verified_stream(engine,current,prompt,count,*,stop_token=None,on_token=None,check=None,proposer=history_draft,adaptive_width=False,max_consecutive_misses=1,max_verification_width=None,retry_budget=0,retry_cooldown=2,initial_verification_width=4):
    """Greedy verification after prefill: expose the known anchor immediately.
    Never emit an unverified draft or retain KV beyond the accepted prefix.
    By default, one completely missed verification disables drafting. A bounded
    private experiment may give an independent drafter up to three misses.
    """
    if check is None:check=lambda:None
    ids=[];history=list(prompt);trace=hashlib.sha256()
    if type(max_consecutive_misses) is not int or not 1<=max_consecutive_misses<=3:raise ValueError("draft miss budget")
    if type(retry_budget) is not int or not 0<=retry_budget<=2 or type(retry_cooldown) is not int or not 1<=retry_cooldown<=4:raise ValueError("bounded retry policy")
    if max_verification_width is not None and (not adaptive_width or max_verification_width not in (4,8,16) or max_verification_width>getattr(engine,"single_prefill_rows",4)):raise ValueError("verification width exceeds engine reserve")
    retry_at=None
    calls=verifications=extra=misses=0;allow_draft=True
    # Independent bounded ladder: only grow after a fully accepted round.
    maximum=8 if adaptive_width and getattr(engine,"single_prefill_rows",4)>=8 else 4
    if max_verification_width is not None:maximum=max_verification_width
    if type(initial_verification_width) is not int or initial_verification_width not in (4,8,16) or initial_verification_width>maximum:raise ValueError("initial verification width exceeds engine reserve")
    width=initial_verification_width;proposed_total=0;largest_width=1
    def emit(token,logits):
        trace.update(logits.tobytes());ids.append(token);history.append(token)
        if on_token is not None:on_token(tuple(ids))
    while len(ids)<count:
        check();anchor=int(current.argmax());emit(anchor,current)
        if anchor==stop_token or len(ids)==count:break
        if retry_at is not None and len(ids)>=retry_at:
            allow_draft=True;misses=0;width=4;retry_at=None
        cap=min(width-1,count-len(ids)-1)
        proposal,witness=proposer(history,cap) if allow_draft and cap else ([],0)
        if len(proposal)>cap or any(type(t) is not int or not 0<=t<engine.cfg.vocab for t in proposal):
            raise ValueError("invalid stream lookup proposal")
        if not proposal or witness<2:
            current=engine.step(anchor);calls+=1;check();continue
        pos=engine.pos
        proposed_total+=len(proposal);largest_width=max(largest_width,1+len(proposal))
        verified=engine.batch_step([anchor]+proposal);calls+=1;verifications+=1;check()
        matched=0
        for j,t in enumerate(proposal):
            if int(verified[j].argmax())!=t:break
            emit(t,verified[j]);matched+=1;extra+=1
            if t==stop_token:
                engine.rewind(pos+matched)
                if isinstance(proposer,HistoryFirstDraft):proposer.feedback(matched)
                return dict(tokens=ids,logits_sha256=trace.hexdigest(),target_calls=calls,verification_calls=verifications,extra_accepted=extra,proposed_total=proposed_total,largest_width=largest_width)
        engine.rewind(pos+1+matched)
        current=verified[matched].copy()
        if isinstance(proposer,HistoryFirstDraft):
            proposer.feedback(matched)
            # Keep the other source available, but reduce the width after a miss.
            if not matched:width=4
        elif matched==0:
            misses+=1;allow_draft=misses<max_consecutive_misses
            if not allow_draft and retry_budget:
                retry_budget-=1;retry_at=len(ids)+retry_cooldown;width=4
        else:misses=0
        if matched and adaptive_width:
            if matched==len(proposal) and 1+len(proposal)==width:width=min(maximum,2*width)
            elif matched<len(proposal):width=max(2,min(4,matched+1))
    return dict(tokens=ids,logits_sha256=trace.hexdigest(),target_calls=calls,verification_calls=verifications,extra_accepted=extra,proposed_total=proposed_total,largest_width=largest_width)
