import hashlib,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .speculative import decode_verified_stream,HistoryFirstDraft
from .standalone import LocalEngine,parser,validate_options,available_ram,MIB
from .test_standalone import make_gguf

def logits(token):
    a=np.full(32,-1,np.float32);a[token]=5;return a

class Toy:
    cfg=SimpleNamespace(vocab=32)
    def __init__(self):self.pos=8;self.calls=0;self.events=[]
    def step(self,t):
        self.events.append(("step",t));self.pos+=1;self.calls+=1;return logits((t+1)%32)
    def batch_step(self,tokens):
        self.events.append(("batch",list(tokens)));self.pos+=len(tokens);self.calls+=1
        return np.array([logits((t+1)%32) for t in tokens])
    def rewind(self,pos):self.pos=pos

class VerifiedStream(unittest.TestCase):
    def test_exact_verified_stopping_and_early_anchor(self):
        e=Toy();frames=[]
        def emit(s):frames.append(s);e.events.append(("emit",s))
        def proposing(h,n):return [h[-1]+i+1 for i in range(n)],2
        out=decode_verified_stream(e,logits(10),[1]*8,8,stop_token=12,on_token=emit,proposer=proposing)
        self.assertEqual(out["tokens"],[10,11,12]);self.assertEqual(out["extra_accepted"],2)
        self.assertEqual(e.events[0],("emit",(10,)));self.assertEqual(e.events[1][0],"batch")
        self.assertEqual(e.pos,10);self.assertEqual(frames,[(10,),(10,11),(10,11,12)])
        self.assertEqual(out["logits_sha256"],hashlib.sha256(b"".join(logits(i).tobytes() for i in (10,11,12))).hexdigest())
    def test_mismatch_and_request_backoff_never_exposes_draft(self):
        e=Toy();frames=[]
        out=decode_verified_stream(e,logits(10),[1]*8,7,on_token=frames.append,proposer=lambda h,n:([30]*n,2))
        self.assertEqual(out["tokens"],list(range(10,17)));self.assertEqual(out["verification_calls"],1)
        self.assertEqual(out["extra_accepted"],0);self.assertEqual(e.pos,14)
        self.assertEqual([x[-1] for x in frames],list(range(10,17)))
    def test_real_fixture_prefix_cache_text_and_logits_exact(self):
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as td:
            model=Path(td)/"test.gguf";sha=make_gguf(model,yi_chat=True)
            opts=["serve","--model",str(model),"--sha256",sha,"--context","96","--ram-mib","16","--batch-prefill","--prefix-cache"]
            def run(flag):
                args=parser().parse_args(opts+flag);validate_options(args)
                with LocalEngine(args) as runtime:
                    frames=[];p={"text":"Hello Hello Hello, Hello","max_new_tokens":8,"cache_session":"a"*32}
                    a=runtime.generate_text(p,on_progress=lambda n,t:frames.append((n,t)))
                    b=runtime.generate_text(dict(p,text=p["text"]+" Hello?"))
                    self.assertGreater(b["prefix_cache_tokens"],0)
                    self.assertEqual(frames[-1],(len(a["tokens"]),a["text"]))
                    return a,b,frames
            x,y=run([]),run(["--verified-stream-lookup"])
            for a,b in zip(x[:2],y[:2]):
                self.assertEqual(a["tokens"],b["tokens"]);self.assertEqual(a["logits_sha256"],b["logits_sha256"])
                self.assertEqual(a["stop_reason"],b["stop_reason"])
            self.assertEqual(x[2],y[2])
    def test_adaptive_ladder_only_grows_after_verified_full_round(self):
        e=Toy();e.single_prefill_rows=8;frames=[]
        def proposing(h,n):return [(h[-1]+i+1)%32 for i in range(n)],2
        out=decode_verified_stream(e,logits(10),[1]*8,18,on_token=frames.append,proposer=proposing,adaptive_width=True)
        self.assertEqual(out['tokens'],list(range(10,28)))
        self.assertEqual(out['largest_width'],8)
        self.assertEqual(e.events[0],('batch',[10,11,12,13]))
        self.assertEqual(e.events[1],('batch',list(range(14,22))))
        self.assertEqual(e.pos,25)
        self.assertEqual([x[-1] for x in frames],list(range(10,28)))
        ref=Toy();ref.single_prefill_rows=8
        fixed=decode_verified_stream(ref,logits(10),[1]*8,18,proposer=proposing)
        self.assertEqual(out['logits_sha256'],fixed['logits_sha256'])
        self.assertLess(out['target_calls'],fixed['target_calls'])
    def test_adaptive_wide_miss_rolls_back_and_disables_drafts(self):
        e=Toy();e.single_prefill_rows=8;frames=[]
        def proposing(h,n):return ([(h[-1]+i+1)%32 for i in range(n)] if n<4 else [31]*n),2
        out=decode_verified_stream(e,logits(10),[1]*8,18,on_token=frames.append,proposer=proposing,adaptive_width=True)
        self.assertEqual(out['tokens'],list(range(10,28)))
        self.assertEqual(out['largest_width'],8)
        self.assertEqual(out['verification_calls'],2)
        self.assertEqual(e.pos,25)
        self.assertEqual([x[-1] for x in frames],list(range(10,28)))
    def test_private_neural_drafter_bounded_misses(self):
        e=Toy();tries=[]
        def proposer(h,n):
            tries.append(h[-1]);return ([30]*n if len(tries)<3 else [(h[-1]+i+1)%32 for i in range(n)]),2
        out=decode_verified_stream(e,logits(10),[1]*8,10,proposer=proposer,max_consecutive_misses=3)
        self.assertEqual(out['tokens'],list(range(10,20)))
        self.assertGreater(out['extra_accepted'],0)
        self.assertGreaterEqual(out['verification_calls'],3)
        with self.assertRaises(ValueError):decode_verified_stream(Toy(),logits(10),[1],5,max_consecutive_misses=4)
    def test_source_backoff_independent_both_directions(self):
        for first in ("history","native"):
            with self.subTest(first=first):
                def good(h,n):return [(h[-1]+i+1)%32 for i in range(n)],2
                def bad(h,n):return [31]*n,2
                # In the native-first case history initially has no witness.
                def history(h,n):
                    return bad(h,n) if first=="history" else (([],0) if h[-1]==10 else good(h,n))
                e=Toy();frames=[]
                source=HistoryFirstDraft(good if first=="history" else bad,history)
                out=decode_verified_stream(e,logits(10),[1]*8,10,proposer=source,on_token=frames.append)
                self.assertEqual(out["tokens"],list(range(10,20)))
                self.assertEqual(source.disabled,{first})
                self.assertGreater(source.stats["native" if first=="history" else "history"]["accepted"],0)
                self.assertEqual(out["logits_sha256"],hashlib.sha256(b"".join(logits(i).tobytes() for i in range(10,20))).hexdigest())
                self.assertEqual([x[-1] for x in frames],list(range(10,20)))
    def test_history_priority_and_both_misses_revert_to_greedy(self):
        calls=[]
        source=HistoryFirstDraft(lambda h,n:(calls.append("native") or [31]*n,2),lambda h,n:(calls.append("history") or [31]*n,2))
        out=decode_verified_stream(Toy(),logits(10),[1]*8,10,proposer=source)
        self.assertEqual(calls,["history","native"])
        self.assertEqual(source.disabled,{"history","native"})
        self.assertEqual(out["tokens"],list(range(10,20)))
        self.assertEqual(out["verification_calls"],2)
    def test_invalid_combinations(self):
        with tempfile.TemporaryDirectory() as td:
            m=Path(td)/"t.gguf";sha=make_gguf(m)
            args=parser().parse_args(["serve","--model",str(m),"--sha256",sha,"--context","16","--ram-mib","8","--verified-stream-lookup"])
            with self.assertRaises(ValueError):validate_options(args)
if __name__=="__main__":unittest.main()
