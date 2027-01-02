"""Probability-prioritized draft tree; all tokens remain untrusted.
One greedy rollout seeds conditional distributions at every known prefix.
Only off-path expansions need another draft-model call.
"""
import heapq,math

def build_probability_tree(fetch,history,*,budget=15,depth=7,top=8,max_calls=15):
    if not 1<=budget<=15 or not 1<=depth<=7 or not 2<=top<=8 or type(max_calls) is not int or not 1<=max_calls<=15:raise ValueError("tree draft bounds")
    history=tuple(history);known={};heap=[];rows={():0};children=[];serial=0;calls=0
    def seed(path,n):
        nonlocal calls
        result=fetch(list(history+path),n,top);calls+=1
        tokens=result['tokens'];probs=result['completion_probabilities']
        if not 0<len(tokens)<=n or len(probs)<len(tokens):raise ValueError("draft response")
        for t,r in zip(tokens,probs):
            if type(t) is not int or r['id']!=t:raise ValueError("draft token probability identity")
            choices={t:float(r['logprob'])}
            for z in r.get('top_logprobs',[]):
                if type(z.get('id')) is int:choices[z['id']]=float(z['logprob'])
            if any(not math.isfinite(lp) or lp>0 for lp in choices.values()):raise ValueError("draft probability")
            known[path]=choices;path=path+(t,)
    def expand(path,score):
        nonlocal serial
        if path not in known:
            if calls>=max_calls:return
            seed(path,1)
        for token,lp in known[path].items():
            serial+=1;heapq.heappush(heap,(-(score+lp),serial,path+(token,)))
    seed((),depth+1);expand((),0.0)
    while heap and len(children)<budget:
        neg,_,path=heapq.heappop(heap)
        if path in rows:raise RuntimeError("duplicate tree path")
        children.append((rows[path[:-1]],path[-1]));rows[path]=len(children)
        if len(path)<depth and (len(children)<budget or path in known):expand(path,-neg)
    frontier=list(heap)
    for path in rows:
        if path and path in known:
            # At max depth or an unexpanded final node, next token may be a useful future anchor.
            if len(path)==depth or not any(p==rows[path] for p,_ in children):
                for token,lp in known[path].items():
                    serial+=1
                    # Reconstruct the exact cumulative probability using the cached distributions.
                    score=sum(known[path[:j]][path[j]] for j in range(len(path)))
                    frontier.append((-(score+lp),serial,path+(token,)))
    candidates=[];seen=set()
    for _,_,path in sorted(frontier):
        if path not in rows and path not in seen and path[:-1] in rows:
            candidates.append(path);seen.add(path)
        if len(candidates)>=8:break
    return children,{'calls':calls,'nodes':len(children),'frontier':candidates}
