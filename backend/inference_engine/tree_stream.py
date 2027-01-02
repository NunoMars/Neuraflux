"""Streaming compact tree: committed target logits only, exact EOS rollback."""
import hashlib
from .probability_tree import build_probability_tree

def decode_compact_tree(engine,current,prompt,count,*,fetch,stop_token=None,on_token=None,check=lambda:None):
    ids=[];history=list(prompt);trace=hashlib.sha256();calls=verified=extra=proposed=0;largest=1
    def emit(token,logits):
        ids.append(token);history.append(token);trace.update(logits.tobytes())
        if on_token is not None:on_token(tuple(ids))
    while len(ids)<count:
        check();anchor=int(current.argmax());emit(anchor,current)
        if anchor==stop_token or len(ids)==count:break
        depth=min(7,count-len(ids)-1)
        if not depth:
            current=engine.step(anchor);calls+=1;check();continue
        tree,_=build_probability_tree(fetch,history,budget=min(7,2*depth+1),depth=depth,top=8,max_calls=1)
        pos=engine.pos
        matched,logits,current=engine.verify_tree(anchor,tree);calls+=1;verified+=1;check()
        proposed+=len(tree);largest=max(largest,len(tree)+1)
        if len(matched)>depth:raise RuntimeError("tree length")
        for j,(token,v) in enumerate(zip(matched,logits)):
            emit(token,v);extra+=1
            if token==stop_token:
                engine.rewind(pos+1+j)
                return dict(tokens=ids,logits_sha256=trace.hexdigest(),target_calls=calls,verification_calls=verified,extra_accepted=extra,proposed_total=proposed,largest_width=largest)
    return dict(tokens=ids,logits_sha256=trace.hexdigest(),target_calls=calls,verification_calls=verified,extra_accepted=extra,proposed_total=proposed,largest_width=largest)
