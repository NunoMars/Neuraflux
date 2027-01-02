"""Curated, revision-pinned model downloads. Network only on explicit selection.

Qualification describes bounded engine evidence, not model accuracy certification.
No weights are bundled. Downloaded bytes are authenticated before publication.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,os,re,shutil,tempfile,threading,urllib.request,urllib.parse,time,errno,ctypes,sys

GIB=2**30
DISK_RESERVE=15*GIB
CHUNK=1024**2

@dataclass(frozen=True)
class QualifiedModel:
    title:str
    parameters:str
    quant:str
    repo:str
    revision:str
    filename:str
    size:int
    sha256:str
    licence:str
    capability:str
    evidence:str
    limitation:str
    @property
    def url(self):return f'https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}'
    @property
    def card(self):return f'https://huggingface.co/{self.repo}/tree/{self.revision}'

QUALIFIED_MODELS=(
    QualifiedModel('TinyLlama Chat','1.1B','Q4_0','TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF','52e7645ba7c309695bec7ac98f4f005b139cf465','tinyllama-1.1b-chat-v1.0.Q4_0.gguf',637699456,'da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556','Apache-2.0','Light conversational assistance, short examples and low-memory experimentation.','Real native desktop generation and measured 10.88 tokens/s on one two-token RTX2050 test.','Small capacity; not a reliable complex coding or factual reasoning model. Short smoke only.'),
    QualifiedModel('OpenLLaMA 3B','3B','Q4_0','SlyEcho/open_llama_3b_gguf','0efc97a630ab3abcebc8c16d8a844e1996b42cc5','open-llama-3b-q4_0.gguf',1928746720,'9a496b3352a7153be348279eb9205901524b71659e1b8700217d61b24af16b68','Apache-2.0','Base text continuation, experimentation and adapter research.','Real inference, matched 384 token IDs in a llama.cpp technical comparison and validated LoRA pilot.','Base model: no native instruction template; quality is not certified.'),
    QualifiedModel('Mistral 7B Instruct v0.2','7B','Q8_0','TheBloke/Mistral-7B-Instruct-v0.2-GGUF','3a6fbf4a41a1d52e415a4958cde6856d34b2db93','mistral-7b-instruct-v0.2.Q8_0.gguf',7695857952,'f326f5f4f137f3ad30f8c9cc21d4d39e54476583e8306ee2931d5a022cb85b06','Apache-2.0','Instruction-following text assistance and everyday coding examples.','Public 0.9.8 matched 48/48 IDs in four paired Studio chats; 1.85x decode throughput on the measured optional CPU/GPU route.','Optimized route is hardware-specific; floating-point logits not bitwise identical.'),
    QualifiedModel('OpenLLaMA 13B','13B','Q8_0','maddes8cht/openlm-research-open_llama_13b-gguf','d0b18a9e861929332a7d43ecd2f5efdd1f15059b','openlm-research-open_llama_13b-Q8_0.gguf',13831353952,'fad86df69188f5748f42d4e1b7f32f6bfb7291caf84803cf3e7c33b94bd3e1f3','Apache-2.0','Base continuation and larger-model adapter research.','Public 0.9.9 on RTX2050 with optional two-physical-drive mirror: 69.44s to 18.21s first frame; 81.61s to 30.42s second exchange, exactly matched six IDs and logits.','Generic text roles rather than native chat; special mirror is optional and must be prepared separately. Decode ~0.41 tokens/s on that hardware.'),
    QualifiedModel('Yi 1.5 34B Chat','34B','Q4_0','second-state/Yi-1.5-34B-Chat-GGUF','428647f8074bc293667a8e7a019b425939535853','Yi-1.5-34B-Chat-Q4_0.gguf',19466529440,'604ed72026eb835e2c7d5ceb22fb5c0c7a2f14b33a5e3235717507847265a4dd','Apache-2.0','Native Yi ChatML text assistant; larger capacity for conversation and complex text.','Real 0.9.9 Studio on 4 GiB RTX2050: Blue/Green answers, second exchange 146.08s to 80.00s with retained prefix, exact two IDs and logits.','Slow on the measured laptop; no broad accuracy or competitive speed claim.'),
)


def _allowed_url(url):
    x=urllib.parse.urlsplit(url);host=x.hostname or ''
    # Model file is pinned to HF; downloads may redirect to its file/CDN host.
    if x.scheme!='https' or x.username is not None or x.password is not None or x.port not in (None,443) or not (host=='huggingface.co' or host.endswith('.huggingface.co') or host.endswith('.hf.co')):raise ValueError('unapproved model download origin')
    return url

class ModelRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return super().redirect_request(req,fp,code,msg,headers,_allowed_url(newurl))


def _open(url):
    request=urllib.request.Request(_allowed_url(url),headers={'User-Agent':'Neuraflux Qualified Model Gallery','Accept-Encoding':'identity'})
    return urllib.request.build_opener(ModelRedirect()).open(request,timeout=20)


def checked_folder(folder):
    root=Path(folder).absolute()
    for p in (root,*root.parents):
        st=p.lstat()
        if p.is_symlink() or getattr(st,'st_file_attributes',0)&0x400:raise ValueError('Choose a regular local directory, not a redirected path')
    if not root.is_dir():raise ValueError('Choose an existing model directory')
    if os.name=='nt' and len(root.drive)!=2:raise ValueError('Choose a local drive')
    return root


def _check_model(model):
    if model not in QUALIFIED_MODELS or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',model.repo) or not re.fullmatch(r'[0-9a-f]{40}',model.revision) or not re.fullmatch(r'[A-Za-z0-9_.-]+\.gguf',model.filename) or not re.fullmatch(r'[0-9a-f]{64}',model.sha256) or not 1<=model.size<=64*GIB:raise ValueError('Model is not in the qualified catalog')


def _cancel(flag):
    if flag.is_set():raise InterruptedError('Model download cancelled')


def _check_existing(path,model,flag,progress):
    if path.is_symlink() or getattr(path.lstat(),'st_file_attributes',0)&0x400 or not path.is_file() or path.stat().st_size!=model.size:raise ValueError('Existing file does not match model; choose another folder')
    h=hashlib.sha256();done=0
    with path.open('rb') as f:
        while data:=f.read(CHUNK):
            _cancel(flag);h.update(data);done+=len(data);progress(done,model.size,'Verifying existing file')
    if done!=model.size or h.hexdigest()!=model.sha256:raise ValueError('Existing file SHA-256 mismatch; no overwrite')
    return path



_LEASE_MAGIC=b"NEURAFLUX_GALLERY_PART_V1\n"


def _lock_lease(handle):
    handle.seek(0)
    if os.name=="nt":
        import msvcrt
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)


def cleanup_stale_transfers(root,*,now=None):
    """Only app-owned, marked, unlocked and old partials, on explicit download.
    Never delete a model, unmarked file, verified retained transfer or directory.
    """
    root=checked_folder(root);now=time.time() if now is None else now;removed=0
    with os.scandir(root) as items:
        for index,item in enumerate(items):
            if removed>=64 or index>=4096:break
            if not re.fullmatch(r"\.neuraflux-model-[a-zA-Z0-9_]{8}\.part",item.name) or not item.is_file(follow_symlinks=False):continue
            part=Path(item.path);lease=part.with_suffix(".lease")
            try:
                if part.is_symlink() or lease.is_symlink() or not lease.is_file() or getattr(part.lstat(),'st_file_attributes',0)&0x400 or getattr(lease.lstat(),'st_file_attributes',0)&0x400:continue
                if now-max(part.stat().st_mtime,lease.stat().st_mtime)<24*3600:continue
                with lease.open('r+b') as handle:
                    _lock_lease(handle);handle.seek(0)
                    if handle.read(len(_LEASE_MAGIC)+1)!=_LEASE_MAGIC:continue
                    if part.is_symlink() or now-part.stat().st_mtime<24*3600:continue
                    part.unlink();removed+=1
                lease.unlink()
            except OSError:continue # active transfer, race, or inaccessible path
    return removed


def _publish_no_replace(tmp,dest):
    if os.name=="nt":os.rename(tmp,dest);return
    if sys.platform.startswith('linux'):
        lib=ctypes.CDLL(None,use_errno=True);rename=getattr(lib,'renameat2',None)
        if rename is not None:
            rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint];rename.restype=ctypes.c_int
            if rename(-100,os.fsencode(tmp),-100,os.fsencode(dest),1)==0:return
            err=ctypes.get_errno()
            if err not in (errno.ENOSYS,errno.EINVAL,errno.EOPNOTSUPP):raise OSError(err,os.strerror(err),str(dest))
    os.link(tmp,dest)

def download_qualified(model,folder,*,cancel=None,progress=None,opener=None):
    """Explicit action: never overwrite and never load a partial file."""
    _check_model(model);root=checked_folder(folder);cancel=cancel or threading.Event();progress=progress or (lambda *args:None);opener=opener or _open
    dest=root/model.filename
    _cancel(cancel)
    if dest.exists() or dest.is_symlink():return _check_existing(dest,model,cancel,progress)
    cleanup_stale_transfers(root)
    if shutil.disk_usage(root).free<model.size+DISK_RESERVE:raise MemoryError(f'Need {model.size/GIB:.2f} GiB plus {DISK_RESERVE/GIB:.0f} GiB free-space reserve')
    fd,tmp=tempfile.mkstemp(prefix='.neuraflux-model-',suffix='.part',dir=root);tmp=Path(tmp)
    lease=tmp.with_suffix('.lease');handle=None;preserve=False;lease_owned=False
    try:
        handle=lease.open('xb+');lease_owned=True;handle.write(_LEASE_MAGIC);handle.flush();_lock_lease(handle)
        out=os.fdopen(fd,'wb');fd=None
        with out,opener(model.url) as reply:
            if hasattr(reply,'geturl'):_allowed_url(reply.geturl())
            if getattr(reply,'status',200)!=200:raise ValueError('Unexpected model response')
            length=reply.headers.get('Content-Length')
            if length is not None and (not length.isdecimal() or int(length)!=model.size):raise ValueError('Pinned model length mismatch')
            h=hashlib.sha256();done=0
            while True:
                _cancel(cancel)
                if shutil.disk_usage(root).free<DISK_RESERVE+model.size-done:raise MemoryError('Free-space reserve would be violated')
                b=getattr(reply,"read1",reply.read)(CHUNK)
                if not b:break
                if done+len(b)>model.size:raise ValueError('Model exceeds pinned length')
                out.write(b);h.update(b);done+=len(b);progress(done,model.size,'Downloading and verifying')
            _cancel(cancel)
            if done!=model.size or h.hexdigest()!=model.sha256:raise ValueError('Model integrity check failed')
            out.flush();os.fsync(out.fileno())
        _cancel(cancel)
        # Windows rename refuses an existing destination; POSIX rename can
        # overwrite, so use a same-volume hard link there. Never replace.
        try:_publish_no_replace(tmp,dest)
        except FileExistsError:return _check_existing(dest,model,cancel,progress)
        except OSError as exc:
            # Keep authenticated bytes if a filesystem cannot publish atomically.
            preserve=True;handle.seek(0);handle.truncate();handle.write(b"VERIFIED_GALLERY_TRANSFER\n");handle.flush()
            raise OSError(f"Verified model retained at {tmp}; choose a filesystem that supports atomic publication") from exc
        return dest
    finally:
        if fd is not None:
            try:os.close(fd)
            except OSError:pass
        if handle is not None:handle.close()
        if not preserve:
            for path in ((tmp,lease) if lease_owned else (tmp,)):
                try:path.unlink()
                except FileNotFoundError:pass
