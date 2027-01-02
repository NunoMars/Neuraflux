"""Local, explicit Yi 34B Q4 experimental accelerator. Immutable model, pack,
native CPU library and sidecar runtime pins; no downloads or public network.
Only the main engine emits verified tokens. Not a general 34B claim.
"""
import ctypes as C, hashlib, http.client, json, os, secrets, shutil, socket, subprocess, sys, threading, time
from importlib.resources import files
from pathlib import Path
from .dual_nvme_gguf import _regular_path,_unique_object
from .dual_route_13b import physical_disk_numbers,dual_host_load_reservation
from .retained_draft import RetainedDraft
MIB=2**20
TARGET_SHA='604ed72026eb835e2c7d5ceb22fb5c0c7a2f14b33a5e3235717507847265a4dd'
DRAFT_SHA='e0671cd5607f38d8e6354a2d194e88ca98886a77c617b532367162d6efb25c8e'
INDEX_SHA='575828c2ca264af72a36f79152ddce340d3b238e50ec12a10d6d9b6d880ac702'
CPU_SHA='1104a0810fb2ee25f09d72840e2fed0170dceee7e30f83669355b790fb9fc1d1'
TRAINED_ADAPTER_MIB=64
TOTAL=8832;COMPACT_TOTAL=7168;DRAFT=3008;GPU=2528;CONTEXT=256;PHYSICAL=TOTAL+4900
EXPECTED=dict(ram_weights=5044695040,gpu_weights=2481991680,disk_weights=11938332672,host_working_upper=860672000,gpu_scratch=165488640)


COMPACT_EXPECTED=dict(ram_weights=3285839872,gpu_weights=2481991680,disk_weights=13697187840,host_working_upper=860672000,gpu_scratch=165488640)


def admit_value_lora(root,digest,*,base_sha,layers,input_width,output_width):
    """Bounded schema-1 value projection LoRA metadata; payload is verified on load.

    This experimental route only admits small value-projection overlays. The
    CPU grouped-matrix path is excluded and actual tensor shapes/hashes are
    verified independently by the engine before any generation.
    """
    import math,re
    p=Path(root)/'manifest.json'
    if p.is_symlink() or p.stat().st_size>1024*1024:raise ValueError('adapter manifest size/path')
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('adapter manifest integrity')
    m=json.loads(raw,object_pairs_hook=_unique_object)
    if not isinstance(m,dict) or set(m)!={'schema','base_sha256','layout','targets'} or type(m['schema']) is not int or m['schema']!=1 or m['base_sha256']!=base_sha or m['layout']!='direct_gguf_rows':raise ValueError('compact adapter contract')
    targets=m['targets']
    if not isinstance(targets,dict) or not 1<=len(targets)<=layers:raise ValueError('compact adapter targets')
    payload=0
    for k,row in targets.items():
        match=re.fullmatch(r'b(0|[1-9][0-9]*)\.v',k)
        if not match or int(match[1])>=layers or not isinstance(row,dict) or set(row)!={'rank','alpha','A','B'}:raise ValueError('compact adapter target')
        rank,alpha=row['rank'],row['alpha']
        if type(rank) is not int or not 1<=rank<=4 or type(alpha) not in (int,float) or not math.isfinite(alpha) or abs(alpha)>32:raise ValueError('compact adapter rank/scale')
        for name,n in (('A',4*rank*input_width),('B',4*rank*output_width)):
            spec=row[name]
            if not isinstance(spec,dict) or set(spec)!={'bytes','sha256'} or type(spec['bytes']) is not int or spec['bytes']!=n or not isinstance(spec['sha256'],str) or not re.fullmatch(r'[0-9a-f]{64}',spec['sha256']):raise ValueError('compact adapter tensor metadata')
            payload+=n
    if payload>TRAINED_ADAPTER_MIB*MIB:raise MemoryError('compact adapter budget')
    return payload


def admit_compact_adapter(root,digest):
    return admit_value_lora(root,digest,base_sha=TARGET_SHA,layers=60,input_width=7168,output_width=1024)

def prepare_mirror(model,destination):
    """Explicit local copy of authenticated Q4 tails, never writes the model."""
    from .gguf_direct import describe
    from .dual_q4_nvme import q4_selection
    from .dual_route_13b import copy_verified_tails
    if sys.platform!='win32':raise ValueError('qualified Yi34B dual-drive route is Windows-only')
    source=_regular_path(model);target=Path(destination).absolute();parent=_regular_path(target.parent,directory=True)
    if target.exists() or target.is_symlink() or physical_disk_numbers(source)&physical_disk_numbers(parent):raise ValueError('Select a new folder on a distinct physical disk')
    raw=files(__package__).joinpath('yi34b_index.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=INDEX_SHA:raise ValueError('bundled Yi34B mirror identity')
    index=json.loads(raw,object_pairs_hook=_unique_object)
    if index['source_sha256']!=TARGET_SHA or index['payload']>6*2**30:raise ValueError('Yi34B mirror source or cap')
    if shutil.disk_usage(parent).free<15*2**30+index['payload']+len(raw):raise MemoryError('Mirror preparation requires 15 GiB free after the copy')
    _,manifest=describe(source,TARGET_SHA,CONTEXT)
    return copy_verified_tails(source,target,manifest,index,raw,selection=q4_selection,cap=6*2**30)

def profile_total(config):
    return COMPACT_TOTAL if config.get("policy") in ("compact7","compact7_pinned") else TOTAL

def digest(path):
    with _regular_path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read_config(path,verify=False):
    p=_regular_path(path)
    if p.stat().st_size>8192:raise ValueError('bounded Yi34B profile')
    row=json.loads(p.read_bytes(),object_pairs_hook=_unique_object)
    if set(row)!={'pack','cpu_dll','draft_model','runtime_dir','policy'} or row['policy'] not in ('wide','wide_fast','compact7','compact7_pinned'):raise ValueError('Yi34B profile schema or unqualified policy')
    if any(not isinstance(row[k],str) for k in row):raise ValueError('Yi34B profile path')
    row={**row,'pack':_regular_path(row['pack'],directory=True),'cpu_dll':_regular_path(row['cpu_dll']),'draft_model':_regular_path(row['draft_model']),'runtime_dir':_regular_path(row['runtime_dir'],directory=True)}
    _regular_path(row['pack']/'tails.bin')
    if digest(row['pack']/'index.json')!=INDEX_SHA:raise ValueError('Yi34B index pin')
    if row['cpu_dll'].suffix.lower()!='.dll' or row['draft_model'].suffix.lower()!='.gguf':raise ValueError('Yi34B artifact kind')
    if shutil.disk_usage(row['pack']).free<15*2**30:raise MemoryError('Yi34B disk reserve')
    if verify:
        if digest(row['cpu_dll'])!=CPU_SHA or digest(row['draft_model'])!=DRAFT_SHA:raise ValueError('Yi34B draft or CPU pin')
        pins=json.loads(files(__package__).joinpath('yi34b_draft_runtime_pins.json').read_text(encoding='utf-8-sig'))
        runtime=row['runtime_dir']
        seen={x.name for x in runtime.iterdir() if x.suffix.lower() in ('.exe','.dll')}
        if seen!=set(pins):raise ValueError('Yi34B draft runtime file set')
        for name,expected in pins.items():
            if digest(runtime/name)!=expected:raise ValueError('Yi34B draft runtime pin')
    return row


def gpu_sample():
    exe=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/nvidia-smi.exe'
    line=subprocess.check_output([str(exe),'--query-gpu=index,name,memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=4).decode().splitlines()[0].split(',')
    if len(line)!=5 or line[0].strip()!='0' or line[1].strip()!='NVIDIA GeForce RTX 2050':raise ValueError('Yi34B hardware pin')
    return tuple(map(float,line[2:]))


def admit(args,verify=False):
    from .standalone import available_ram
    adapted=getattr(args,'adapter_dir',None) is not None
    if sys.platform!='win32' or args.cmd!='serve' or args.sha256!=TARGET_SHA or args.context!=CONTEXT or args.ram_mib not in (TOTAL,COMPACT_TOTAL,COMPACT_TOTAL+TRAINED_ADAPTER_MIB) or args.gpu_mib!=GPU or args.backend!='hybrid' or args.prefill_block!=16 or not all((args.stream_gpu,args.direct,args.prefetch,args.batch_prefill,args.tail_prefill_head,args.verified_stream_lookup,args.adaptive_stream_lookup,args.prefix_cache,args.retain_generated_prefix,args.nvrtc_sha256,args.nvrtc_builtins_sha256)):
        raise ValueError('Yi34B route identity and qualified layout required')
    if any(getattr(args,x,None) for x in ('dual_nvme_pack','native_cpu_q8','native_draft_model','q8_batch','pinned_io','prefer_pinned_io','borrow_disk','lookup','cpu_q4_block','token_only')):raise ValueError('Yi34B route excludes other experimental backends')
    config=read_config(args.yi34b_config,verify=verify)
    if adapted:
        if config['policy']!='compact7' or args.adapter_ram_mib!=TRAINED_ADAPTER_MIB or args.adapter_gpu_mib is not None:raise ValueError('compact LoRA requires the qualified profile')
        admit_compact_adapter(args.adapter_dir,args.adapter_sha)
    total=profile_total(config)+(TRAINED_ADAPTER_MIB if adapted else 0)
    if args.ram_mib!=total:raise ValueError("Yi34B profile budget mismatch")
    if physical_disk_numbers(args.model)&physical_disk_numbers(config['pack']):raise ValueError('Yi34B requires two independent disks')
    if verify:
        for i in range(6):
            free,temp,util=gpu_sample()
            if free<3960 or temp>62 or util>15 or available_ram()<(total+4900)*MIB:raise MemoryError('Yi34B physical admission')
            if i<5:time.sleep(1)
    else:
        free,temp,util=gpu_sample()
        if free<3960 or temp>62 or util>15 or available_ram()<(total+4900)*MIB:raise MemoryError('Yi34B physical admission')
    return config


class KillOnCloseJob:
    """The CPU drafter cannot outlive the Studio child on Windows."""
    def __init__(self):
        class Basic(C.Structure):
            _fields_=[('per_process',C.c_longlong),('per_job',C.c_longlong),('flags',C.c_uint32),('min_ws',C.c_size_t),('max_ws',C.c_size_t),('active',C.c_uint32),('affinity',C.c_size_t),('priority',C.c_uint32),('sched',C.c_uint32)]
        class IO(C.Structure):_fields_=[(x,C.c_ulonglong) for x in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]
        class Extended(C.Structure):_fields_=[('basic',Basic),('io',IO),('process_mem',C.c_size_t),('job_mem',C.c_size_t),('peak_process',C.c_size_t),('peak_job',C.c_size_t)]
        self.k=C.WinDLL('kernel32',use_last_error=True);self.h=None
        self.k.CreateJobObjectW.argtypes=[C.c_void_p,C.c_wchar_p];self.k.CreateJobObjectW.restype=C.c_void_p
        self.k.SetInformationJobObject.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_uint32];self.k.SetInformationJobObject.restype=C.c_int
        self.k.AssignProcessToJobObject.argtypes=[C.c_void_p,C.c_void_p];self.k.AssignProcessToJobObject.restype=C.c_int
        self.k.CloseHandle.argtypes=[C.c_void_p];self.k.CloseHandle.restype=C.c_int
        self.h=self.k.CreateJobObjectW(None,None)
        if not self.h:raise OSError('Yi34B child job unavailable')
        info=Extended();info.basic.flags=0x2000
        if not self.k.SetInformationJobObject(self.h,9,C.byref(info),C.sizeof(info)):
            self.close();raise OSError('Yi34B child job policy')
    def attach(self,proc):
        if not self.k.AssignProcessToJobObject(self.h,int(proc._handle)):raise OSError('Yi34B child job assignment')
    def close(self):
        if self.h:self.k.CloseHandle(self.h);self.h=None


class DraftSidecar:
    context=256;preload_mib=5120+DRAFT
    def __init__(self,config):
        self.proc=None;self.job=None;self.key=secrets.token_urlsafe(32);self.directory=config['runtime_dir'];self.model=config['draft_model']
        self.policy=config["policy"]
        from .gguf import parse,TOKENIZER_FIELDS
        self.metadata=parse(self.model,include_tokenizer=True)['metadata'];self.tokenizer_fields=TOKENIZER_FIELDS
    def verify_target(self,target):
        from .gguf import parse
        metadata=parse(target,include_tokenizer=True)['metadata']
        if any(metadata.get(k)!=self.metadata.get(k) for k in self.tokenizer_fields):raise ValueError('Yi34B draft vocabulary differs')
    def start(self,target):
        from .standalone import available_ram,model_identity
        self.identity=model_identity(self.model)
        self.verify_target(target)
        if available_ram()<self.preload_mib*MIB:raise MemoryError('sidecar reserve')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));self.port=sock.getsockname()[1]
        server=self.directory/'llama-server.exe'
        try:
            self.job=KillOnCloseJob()
            self.proc=subprocess.Popen([str(server),'-m',str(self.model),'-ngl','0','-t','4','-tb','4','-c',str(self.context),'-np','1','--host','127.0.0.1','--port',str(self.port),'--api-key',self.key,'--no-webui','--no-context-shift','--no-warmup'],cwd=self.directory,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.job.attach(self.proc)
            t=time.monotonic()
            while time.monotonic()-t<40:
                if self.proc.poll() is not None or available_ram()<4096*MIB:raise RuntimeError('Yi34B sidecar startup')
                try:
                    if self.call('/health',timeout=1)[0]==200:break
                except (OSError,ValueError):pass
                time.sleep(.25)
            else:raise TimeoutError('Yi34B sidecar startup')
            if model_identity(self.model)!=self.identity:raise ValueError("Yi34B draft changed during loading")
            if available_ram()<5120*MIB:raise MemoryError('Yi34B post-load sidecar reserve')
        except BaseException:self.close();raise
    def call(self,path,body=None,timeout=10):
        c=http.client.HTTPConnection('127.0.0.1',self.port,timeout=timeout)
        try:
            c.request('GET' if body is None else 'POST',path,body=json.dumps(body) if body is not None else None,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'});r=c.getresponse();return r.status,json.loads(r.read(2*1024*1024))
        finally:c.close()
    def tree_fetch(self,prompt,count):
        def fetch(hist,n,probs):
            from .standalone import model_identity
            if self.proc is None or self.proc.poll() is not None or model_identity(self.model)!=self.identity:raise RuntimeError("Yi34B draft unavailable or changed")
            if hist[:len(prompt)]!=prompt:raise ValueError("Yi34B draft prefix")
            n=min(n,max(0,count-(len(hist)-len(prompt))))
            if not n:return {"tokens":[],"completion_probabilities":[]}
            status,z=self.call('/completion',dict(prompt=hist,n_predict=n,temperature=0,stream=False,return_tokens=True,cache_prompt=True,id_slot=0,n_probs=probs,post_sampling_probs=False))
            if status!=200:raise RuntimeError("Yi34B tree draft contract")
            return z
        return fetch
    def proposer(self,prompt,count,policy):
        def fetch(hist,n):
            from .standalone import model_identity
            if self.proc is None or self.proc.poll() is not None or model_identity(self.model)!=self.identity:raise RuntimeError("Yi34B draft unavailable or changed")
            if hist[:len(prompt)]!=prompt:return [],[]
            n=min(n,max(0,count-(len(hist)-len(prompt))-1))
            if not n:return [],[]
            status,z=self.call('/completion',dict(prompt=hist,n_predict=n,temperature=0,stream=False,return_tokens=True,cache_prompt=True,id_slot=0,n_probs=1,post_sampling_probs=False))
            if status!=200:raise RuntimeError('Yi34B draft contract')
            got=z['tokens'][:n];lp=[float(x['logprob']) for x in z['completion_probabilities'][:len(got)]]
            return got,lp
        return RetainedDraft(fetch,lookahead=7,min_logprob=-1.0)
    def close(self):
        try:
            if self.proc is not None:
                if self.proc.poll() is None:self.proc.terminate();self.proc.wait(timeout=10)
                self.proc=None
        finally:
            if self.job:self.job.close();self.job=None


class PhysicalWatch:
    def __init__(self):
        self.fault=threading.Event();self.stop=threading.Event();self.thread=threading.Thread(target=self.monitor,daemon=True);self.thread.start()
    def monitor(self):
        from .standalone import available_ram
        while not self.stop.wait(.5):
            try:
                v,t,_=gpu_sample()
                if available_ram()>=4096*MIB and v>=512 and t<75:continue
            except Exception:pass
            self.fault.set();return
    def check(self):
        if self.fault.is_set():raise MemoryError('Yi34B physical guard stopped')
    def close(self):self.stop.set();self.thread.join(timeout=5)


def prepare(runtime,args):
    from .nvrtc_pins import pinned_nvrtc
    from .dual_q4_nvme import DualQ4GGUF,DualQ4Cuda
    from .exact_reduction_cuda import ExactReductionCuda
    from .tree_verification import TreeDualQ4GGUF
    with dual_host_load_reservation():
        config=admit(args,verify=True)
        runtime.yi34b_watch=PhysicalWatch();runtime.stack.callback(runtime.yi34b_watch.close)
        runtime.stack.enter_context(pinned_nvrtc(args.nvrtc,(args.nvrtc_sha256,args.nvrtc_builtins_sha256)))
        compact=config["policy"] in ("compact7","compact7_pinned");pinned=config["policy"]=="compact7_pinned";adapted=getattr(args,'adapter_dir',None) is not None;total=profile_total(config)+(TRAINED_ADAPTER_MIB if adapted else 0)
        driver=ExactReductionCuda if config["policy"] in ("wide_fast","compact7","compact7_pinned") else DualQ4Cuda
        g=runtime.device=runtime.stack.enter_context(driver(args.nvrtc,max_bytes=3008*MIB,reserve_bytes=512*MIB))
        if config["policy"] in ("wide_fast","compact7","compact7_pinned"):g.fast_reduction=True
        if g.driver_admission()['payload_cap']//MIB<GPU+128:raise MemoryError('Yi34B driver reserve')
        engine_cls=TreeDualQ4GGUF if compact else DualQ4GGUF
        adapter_args={}
        if adapted:
            from .compact_adapter_tree import CompactAdapterTree
            engine_cls=CompactAdapterTree;adapter_args=dict(adapter_dir=args.adapter_dir,adapter_sha=args.adapter_sha,adapter_ram_budget=TRAINED_ADAPTER_MIB*MIB)
        if pinned:
            from .pinned_ram_tree import PinnedRamTreeGGUF
            engine_cls=PinnedRamTreeGGUF
        e=runtime.engine=runtime.stack.enter_context(engine_cls(args.model,stripe_dir=config['pack'],stripe_cap=6*2**30,stripe_sha=INDEX_SHA,native_dll=config['cpu_dll'],native_sha=CPU_SHA,expected_sha=TARGET_SHA,context=CONTEXT,gpu=g,gpu_budget=GPU*MIB,ram_budget=(total-DRAFT)*MIB,stream_gpu=True,direct=True,prefetch=True,reserve_prefetch=True,single_prefill_rows=16,**adapter_args))
        actual={k:v for k,v in vars(e.plan).items() if k!='tiers'}
        if actual!=(COMPACT_EXPECTED if compact else EXPECTED) or len(e.stripe_index)!=172:raise ValueError('Yi34B qualified placement differs')
        e.enable_pin(1024*MIB);e.wide_enabled=False;e.cpu_enabled=True;e.stripe_enabled=True
        runtime.placement=actual;runtime.yi34b=DraftSidecar(config);runtime.stack.callback(runtime.yi34b.close);runtime.yi34b.start(args.model)
        if pinned:e.enable_ram_pin(1536*MIB);e.ram_pin_async=True
        runtime.yi34b_watch.check();runtime.guard()
