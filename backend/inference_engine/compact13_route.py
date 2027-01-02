"""Opt-in, model-specific OpenLLaMA compact tree profile, never a generic 13B claim."""
import json,shutil,sys,time
from importlib.resources import files
from pathlib import Path
from .dual_nvme_gguf import _regular_path,_unique_object,DualNvmeCuda,DualNvmeGGUF
from .dual_route_13b import SHA,INDEX_SHA,source_tiers,physical_disk_numbers,dual_host_load_reservation,verify_cpu_runtime
from .native_cpu_q8 import NativeCPUQ8GGUF
from .tree_verification import TreeVerifierMixin
from .yi34b_route import DraftSidecar,PhysicalWatch,gpu_sample,digest,admit_value_lora,TRAINED_ADAPTER_MIB
from .compact_adapter_tree import CompactAdapterMixin

MIB=2**20
TARGET_SHA=SHA;DRAFT_SHA='9a496b3352a7153be348279eb9205901524b71659e1b8700217d61b24af16b68'
PAYLOAD=5760;GRAPH_RESERVE=512;DRAFT_RESERVE=2432;TOTAL=PAYLOAD+GRAPH_RESERVE+DRAFT_RESERVE
# 88 matrices, two 2.25 MiB native contexts each plus the 4 MiB shared
# workspace = 400 MiB; retain 112 MiB of graph-specific headroom. The real
# admission floor is unchanged from the earlier 9216 MiB charge.
GRAPH_COUNT=88
assert GRAPH_COUNT*2*(2*MIB+256*1024)+4*MIB+112*MIB==GRAPH_RESERVE*MIB
GPU=2560;CONTEXT=512;PHYSICAL=13440
EXPECTED=dict(ram_weights=4378726400,gpu_weights=2485862400,disk_weights=6965985280,host_working_upper=1618132992,gpu_scratch=174263296)

class Tree13B(TreeVerifierMixin,NativeCPUQ8GGUF,DualNvmeGGUF):pass
class AdapterTree13B(CompactAdapterMixin,Tree13B):pass

def admit_compact_adapter(root,digest):
    # Native Q8 matvecs return corrected output before the overlay; they do not
    # bypass the per-matrix mixin. Refuse any future grouped backend collision.
    if (5120,5120) in getattr(Tree13B,"cpu_shapes",()):raise ValueError("compact adapter CPU group overlap")
    return admit_value_lora(root,digest,base_sha=TARGET_SHA,layers=40,input_width=5120,output_width=5120)

class OpenLlamaDraft(DraftSidecar):
    context=CONTEXT;preload_mib=5120+DRAFT_RESERVE
    def verify_target(self,target):
        from .draft_vocab import DraftVocabulary
        v=DraftVocabulary.from_gguf(target,self.model)
        if v.coverage!=1.0 or any(i!=x for i,x in enumerate(v.target_to_draft)):
            raise ValueError('13B exact token ID mapping required')

def read_config(path,verify=False):
    p=_regular_path(path)
    if p.stat().st_size>8192:raise ValueError('bounded 13B profile')
    raw=json.loads(p.read_bytes(),object_pairs_hook=_unique_object)
    if set(raw)!={'pack','draft_model','runtime_dir'} or any(not isinstance(v,str) for v in raw.values()):raise ValueError('13B profile schema')
    row={**raw,'pack':_regular_path(raw['pack'],directory=True),'runtime_dir':_regular_path(raw['runtime_dir'],directory=True),'draft_model':_regular_path(raw['draft_model']),'policy':'compact7'}
    _regular_path(row['pack']/'tails.bin');source_tiers(row['pack'])
    if row['draft_model'].suffix.lower()!='.gguf' or shutil.disk_usage(row['pack']).free<15*2**30:raise ValueError('13B draft type or disk reserve')
    if verify:
        if digest(row['draft_model'])!=DRAFT_SHA:raise ValueError('13B draft SHA')
        pins=json.loads(files(__package__).joinpath('yi34b_draft_runtime_pins.json').read_text(encoding='utf-8-sig'))
        runtime=row['runtime_dir'];seen={x.name for x in runtime.iterdir() if x.suffix.lower() in ('.exe','.dll')}
        if seen!=set(pins):raise ValueError('13B runtime file set')
        for name,expected in pins.items():
            if digest(runtime/name)!=expected:raise ValueError('13B runtime pin')
        verify_cpu_runtime(runtime)
    return row

def admit(args,verify=False):
    from .standalone import available_ram
    adapted=getattr(args,'adapter_dir',None) is not None
    total=TOTAL+(TRAINED_ADAPTER_MIB if adapted else 0)
    if sys.platform!='win32' or args.cmd!='serve' or args.sha256!=TARGET_SHA or args.context!=CONTEXT or args.ram_mib!=total or args.gpu_mib!=GPU or args.backend!='hybrid' or args.prefill_block!=8 or args.reserve_ram_mib<4096 or not all((args.stream_gpu,args.direct,args.prefetch,args.batch_prefill,args.tail_prefill_head,args.verified_stream_lookup,args.adaptive_stream_lookup,args.prefix_cache,args.retain_generated_prefix,args.nvrtc_sha256,args.nvrtc_builtins_sha256)):
        raise ValueError('13B compact route identity and qualified layout required')
    if any(getattr(args,x,None) for x in ('yi34b_config','dual_nvme_pack','native_cpu_q8','native_draft_model','q8_batch','pinned_io','prefer_pinned_io','borrow_disk','lookup','cpu_q4_block','token_only')):raise ValueError('13B compact excludes other experimental backends')
    if adapted:
        if args.adapter_ram_mib!=TRAINED_ADAPTER_MIB or args.adapter_gpu_mib is not None:raise ValueError("13B compact LoRA cap")
        admit_compact_adapter(args.adapter_dir,args.adapter_sha)
    config=read_config(args.compact13_config,verify=verify)
    if physical_disk_numbers(args.model)&physical_disk_numbers(config['pack']):raise ValueError('13B requires independent physical disks')
    for i in range(6 if verify else 1):
        free,temp,util=gpu_sample()
        if free<3960 or temp>62 or util>15 or available_ram()<max(PHYSICAL,total+args.reserve_ram_mib+128)*MIB:raise MemoryError('13B compact physical admission')
        if verify and i<5:time.sleep(1)
    return config

def prepare(runtime,args):
    from .nvrtc_pins import pinned_nvrtc
    with dual_host_load_reservation():
        config=admit(args,verify=True)
        runtime.compact13_watch=PhysicalWatch();runtime.stack.callback(runtime.compact13_watch.close)
        runtime.stack.enter_context(pinned_nvrtc(args.nvrtc,(args.nvrtc_sha256,args.nvrtc_builtins_sha256)))
        g=runtime.device=runtime.stack.enter_context(DualNvmeCuda(args.nvrtc,max_bytes=GPU*MIB,reserve_bytes=512*MIB))
        if g.driver_admission()['payload_cap']<GPU*MIB:raise MemoryError('13B driver reserve')
        adapted=getattr(args,"adapter_dir",None) is not None
        cls=AdapterTree13B if adapted else Tree13B
        adapter_args=dict(adapter_dir=args.adapter_dir,adapter_sha=args.adapter_sha,adapter_ram_budget=TRAINED_ADAPTER_MIB*MIB) if adapted else {}
        e=runtime.engine=runtime.stack.enter_context(cls(args.model,expected_sha=TARGET_SHA,context=CONTEXT,gpu=g,gpu_budget=GPU*MIB,ram_budget=(PAYLOAD+(TRAINED_ADAPTER_MIB if adapted else 0))*MIB,stream_gpu=True,direct=True,prefetch=True,reserve_prefetch=True,single_prefill_rows=8,stripe_cap=3*2**30,stripe_dir=config['pack'],expected_stripe_index_sha=INDEX_SHA,stripe_source_tiers=source_tiers(config['pack']),native_cpu_runtime=config['runtime_dir'],native_graph_cap=GRAPH_COUNT,**adapter_args))
        actual={k:v for k,v in vars(e.plan).items() if k!='tiers'}
        if actual!=EXPECTED or len(e.cpu_graphs)!=GRAPH_COUNT or not e.correct_q8_residual or e.stripe_manifest_sha!=INDEX_SHA or e.stripe_payload!=2368880640 or not e.stripe_index:raise ValueError('13B compact layout differs')
        e.stripe_enabled=True;runtime.placement=actual
        runtime.compact13=OpenLlamaDraft(config);runtime.stack.callback(runtime.compact13.close);runtime.compact13.start(args.model)
        runtime.compact13_watch.check();runtime.guard()
