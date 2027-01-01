"""Private desktop request/response proof; public API still accepts Bearer.
A port replacement never receives the long-lived bearer or an unsigned trusted
response. Per-request nonce replay cache is bounded and fails closed.
"""
import hashlib,hmac,json,re,secrets,time

WINDOW=90
MAX_NONCES=4096
RESPONSE_HEADER="X-Neuraflux-Response-Proof"


def digest(raw):return hashlib.sha256(raw).hexdigest()

def _sign(secret,*fields):
    if isinstance(secret,str):secret=secret.encode("ascii")
    return hmac.new(secret,"\n".join(fields).encode("utf-8"),hashlib.sha256).hexdigest()


def request_header(secret,method,path,raw):
    stamp=str(int(time.time()));nonce=secrets.token_hex(16);body=digest(raw)
    proof=_sign(secret,"request-v1",method,path,stamp,nonce,body)
    return f"Neuraflux-HMAC {stamp}:{nonce}:{body}:{proof}",nonce


def verify_request(secret,method,path,value,seen):
    match=re.fullmatch(r"Neuraflux-HMAC ([0-9]{1,12}):([0-9a-f]{32}):([0-9a-f]{64}):([0-9a-f]{64})",value)
    if not match:return None
    stamp,nonce,body,proof=match.groups();now=int(time.time());when=int(stamp)
    if abs(now-when)>WINDOW or (method=="GET" and body!=digest(b"")):return None
    if not hmac.compare_digest(proof,_sign(secret,"request-v1",method,path,stamp,nonce,body)):return None
    for key,expiry in list(seen.items()):
        if expiry<now:del seen[key]
    if nonce in seen or len(seen)>=MAX_NONCES:return None
    seen[nonce]=when+WINDOW
    return nonce,body


def response_proof(secret,nonce,status,raw):return _sign(secret,"response-v1",nonce,str(status),digest(raw))


def stream_frame_proof(secret,nonce,seq,frame):
    raw=json.dumps(frame,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
    return _sign(secret,"desktop-stream-v1",nonce,str(seq),digest(raw))
