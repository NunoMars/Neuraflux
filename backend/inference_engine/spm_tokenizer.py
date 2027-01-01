"""Bounded GGUF Llama/SentencePiece score-based merge tokenizer.
Only ordinary text, no special-token parsing or chat templates. Exact byte
fallback, explicit model BOS/EOS policy; unsupported vocabularies refuse.
"""
import heapq,math,re
from .gguf import parse
SPACE="\u2581"
MAX_INPUT_BYTES=8192

class SpmTokenizer:
    def __init__(self,metadata):
        get=lambda k:metadata.get("tokenizer.ggml."+k)
        if get("model")!="llama" or get("pre") not in (None,"default"):
            raise ValueError("unsupported tokenizer model")
        def array(k,elem):
            a=get(k)
            if not isinstance(a,dict) or a.get("element_type")!=elem or type(a.get("count")) is not int or len(a.get("values",[]))!=a["count"]:
                raise ValueError("invalid tokenizer array")
            return a["values"]
        self.pieces=array("tokens",8);self.scores=array("scores",6);self.types=array("token_type",5)
        n=len(self.pieces)
        if not 1<=n<=131072 or len(self.scores)!=n or len(self.types)!=n or len(set(self.pieces))!=n:
            raise ValueError("tokenizer vocabulary geometry")
        if any(not p or len(p.encode("utf-8"))>4096 for p in self.pieces) or not all(math.isfinite(x) for x in self.scores):
            raise ValueError("tokenizer pieces or scores")
        if not set(self.types)<= {1,2,3,6}:raise ValueError("unsupported tokenizer piece types")
        self.normal={p:i for i,(p,t) in enumerate(zip(self.pieces,self.types)) if t==1}
        self.byte={}
        for i,(p,t) in enumerate(zip(self.pieces,self.types)):
            if t==6:
                if not re.fullmatch(r"<0x[0-9A-F]{2}>",p):raise ValueError("invalid byte fallback")
                self.byte[int(p[3:5],16)]=i
        if set(self.byte)!=set(range(256)):raise ValueError("incomplete byte fallback")
        self.bytedecode={v:k for k,v in self.byte.items()}
        self.bos=get("bos_token_id");self.eos=get("eos_token_id");self.unknown=get("unknown_token_id")
        # Legacy OpenLLaMA GGUF omits unknown_token_id but declares a unique, canonical unknown piece.
        if self.unknown is None and self.pieces[0]=="<unk>" and self.types[0]==2 and self.types.count(2)==1:self.unknown=0
        if any(type(x) is not int or not 0<=x<n for x in (self.bos,self.eos,self.unknown)) or len({self.bos,self.eos,self.unknown})!=3 or self.types[self.bos]!=3 or self.types[self.eos] not in (1,3) or self.types[self.unknown]!=2:
            raise ValueError("special-token contract")
        self.add_bos=self._flag(get("add_bos_token"),True)
        self.add_eos=self._flag(get("add_eos_token"),False)
        self.add_prefix=self._flag(get("add_space_prefix"),True)
        if self._flag(get("remove_extra_whitespaces"),False):raise ValueError("unsupported whitespace normalization")
    @staticmethod
    def _flag(value,default):
        if value is None:return default
        if type(value) is not bool:raise ValueError("invalid tokenizer flag")
        return value
    @classmethod
    def from_gguf(cls,path):return cls(parse(path,include_tokenizer=True)["metadata"])
    def encode(self,text,*,add_bos=None,add_eos=None):
        if not isinstance(text,str) or len(text.encode("utf-8"))>MAX_INPUT_BYTES:raise ValueError("text input limit")
        bos=self._flag(add_bos,self.add_bos);eos=self._flag(add_eos,self.add_eos)
        result=[self.bos] if bos else []
        if text:
            symbols=list(((" " if self.add_prefix else "")+text).replace(" ",SPACE))
            n=len(symbols);prev=list(range(-1,n-1));nxt=list(range(1,n+1));nxt[-1]=-1
            revisions=[0]*n;active=[True]*n;heap=[]
            def enqueue(i,j):
                if i<0 or j<0:return
                piece=symbols[i]+symbols[j]
                token=self.normal.get(piece)
                if token is not None:heapq.heappush(heap,(-self.scores[token],i,j,revisions[i],revisions[j]))
            for i in range(n-1):enqueue(i,i+1)
            while heap:
                _,i,j,ri,rj=heapq.heappop(heap)
                if not active[i] or not active[j] or nxt[i]!=j or revisions[i]!=ri or revisions[j]!=rj:continue
                symbols[i]+=symbols[j];active[j]=False;revisions[i]+=1
                nxt[i]=nxt[j]
                if nxt[j]>=0:prev[nxt[j]]=i
                enqueue(prev[i],i);enqueue(i,nxt[i])
            i=0
            while i>=0:
                piece=symbols[i];ident=self.normal.get(piece)
                if ident is not None:result.append(ident)
                else:result.extend(self.byte[b] for b in piece.encode("utf-8"))
                i=nxt[i]
        if eos:result.append(self.eos)
        return result
    def decode(self,ids,*,strip_prefix=False):
        if not isinstance(ids,(list,tuple)) or len(ids)>65536:raise ValueError("token list limit")
        out=bytearray()
        for i in ids:
            if type(i) is not int or not 0<=i<len(self.pieces):raise ValueError("token ID outside vocabulary")
            t=self.types[i]
            # GGUF may explicitly designate a normal piece as EOS (Yi Chat).
            # Generation stops on the declared ID, not on token type.
            if t==3 or i==self.eos:continue
            if t==6:out.append(self.bytedecode[i])
            elif t==2:out.extend("\ufffd".encode("utf-8"))
            else:out.extend(self.pieces[i].replace(SPACE," ").encode("utf-8"))
        text=out.decode("utf-8",errors="replace")
        if strip_prefix and self.add_prefix and text.startswith(" "):text=text[1:]
        return text
