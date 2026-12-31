"""Local Neuraflux service/CLI, independent of the NeuraVium platform.

Only operator-selected, SHA-256-pinned GGUF files and integer token IDs are
admitted. No model downloads, external inference provider, or training. Local
exchange history and Redis cache are explicit opt-in service features.
"""
import argparse
from contextlib import ExitStack
import ctypes
from dataclasses import asdict
import hashlib
import hmac
from importlib.resources import files
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import stat
import secrets
import threading
import sys
import time

from .gguf import parse
from .gguf_direct import GGUFEngine, describe
from .packed import ALIGN, align
from .quant import quant_plan


MIB = 1024**2
MAX_CONTEXT = 4096
MAX_OUTPUT = 128
MAX_BODY = 24 * 1024
HOST_MARGIN = 128 * MIB
GPU_RESIDENT_BACKENDS = ("resident", "graph", "native-half", "aligned-q4", "token-graph", "bundle-graph")
GRAPH_BACKENDS = ("graph", "native-half", "aligned-q4", "token-graph", "bundle-graph")


class RequestDeadline(RuntimeError):
    pass


def available_ram():
    """Physical available RAM; fail closed on an unobservable platform."""
    if sys.platform == "win32":
        value = (ctypes.c_ulonglong * 8)()
        value[0] = 64
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            raise RuntimeError("physical memory observation unavailable")
        return value[2]
    if sys.platform.startswith("linux"):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("physical memory observation unavailable")


def bounded_int(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def model_identity(path):
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("model must be a regular file")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def bound_header(path):
    # The core constructs block mappings before planning weights. Reject an
    # impossible layer count up front, even if an operator pins a malformed file.
    header = parse(path)
    m = header["metadata"]
    if m.get("general.architecture") != "llama":
        raise ValueError("unsupported GGUF architecture")
    bounded_int(m.get("llama.block_count"), "block count", 1, 512)
    bounded_int(m.get("llama.embedding_length"), "embedding width", 1, 131072)
    bounded_int(m.get("llama.feed_forward_length"), "feed-forward width", 1, 524288)
    bounded_int(m.get("llama.attention.head_count"), "attention heads", 1, 1024)
    vocab = m.get("tokenizer.ggml.tokens")
    bounded_int(vocab.get("count") if isinstance(vocab, dict) else None, "vocabulary", 1, 1_000_000)


def validate_options(args):
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        raise ValueError("expected a 64-digit SHA-256")
    args.sha256 = args.sha256.lower()
    args.model = Path(args.model).resolve(strict=True)
    model_identity(args.model)
    bounded_int(args.context, "context", 1, MAX_CONTEXT)
    if args.cmd != "inspect":
        bounded_int(args.reserve_ram_mib, "host reserve", 4096, 1024 * 1024)
        bounded_int(args.deadline_s, "request deadline", 1, 1800)
    if args.cmd != "inspect" or args.ram_mib is not None:
        bounded_int(args.ram_mib, "RAM budget", 1, 1024 * 1024)
    bounded_int(args.gpu_mib, "GPU budget", 0, 1024 * 1024)
    if args.backend in GPU_RESIDENT_BACKENDS:
        bounded_int(args.context, "resident context", 1, 2048)
        if not args.gpu_mib or args.ram_mib is None:
            raise ValueError("resident/graph/native-half require explicit positive GPU and RAM budgets")
        if args.direct or args.prefetch or args.stream_gpu or getattr(args, "batch_prefill", False):
            raise ValueError("resident/graph/native-half do not support hybrid streaming, direct IO or batch prefill")
    if getattr(args, "token_only", False) and args.backend not in ("token-graph","bundle-graph"):
        raise ValueError("token-only requires token-graph or bundle-graph backend")
    if args.cmd == "inspect" and args.ram_mib is None and (args.gpu_mib or args.direct or args.prefetch):
        raise ValueError("placement flags require --ram-mib")
    if args.stream_gpu and args.gpu_mib == 0:
        raise ValueError("GPU streaming requires a positive GPU budget")
    if args.prefetch and not args.direct:
        raise ValueError("prefetch requires --direct")
    if args.direct and sys.platform != "win32" and args.cmd != "inspect":
        raise ValueError("native uncached reads are currently Windows-only")
    adapter_fields=(getattr(args,"adapter_dir",None),getattr(args,"adapter_sha",None),getattr(args,"adapter_ram_mib",None))
    adapter_gpu=getattr(args,"adapter_gpu_mib",None)
    if getattr(args,"pinned_io",False) or getattr(args,"prefer_pinned_io",False):
        if getattr(args,"pinned_io",False) and getattr(args,"prefer_pinned_io",False):raise ValueError("choose one pinned IO policy")
        if (args.backend!="hybrid" or not args.gpu_mib or not (args.direct and args.prefetch and args.stream_gpu)
                or getattr(args,"q8_batch",False) or getattr(args,"borrow_disk",False)
                or any(v is not None for v in adapter_fields)):
            raise ValueError("pinned IO requires hybrid direct prefetch GPU streaming without Q8 batch or adapters")
    if getattr(args,"borrow_disk",False):
        if not (getattr(args,"q8_batch",False) and args.direct and args.prefetch and args.stream_gpu):
            raise ValueError("borrow-disk requires hybrid Q8 batch with direct prefetch GPU streaming")
    if getattr(args,"q8_batch",False):
        if args.backend!="hybrid" or not args.gpu_mib or not args.batch_prefill or any(v is not None for v in adapter_fields):
            raise ValueError("Q8 batch requires hybrid GPU batch-prefill without adapter")
    if getattr(args,"prefix_cache",False) and (args.backend!="hybrid" or not args.batch_prefill or getattr(args,"lookup",False)):
        raise ValueError("prefix cache requires ordinary hybrid batch-prefill")
    if getattr(args,"lookup",False):
        if args.backend!="hybrid" or not args.batch_prefill or any(v is not None for v in adapter_fields) or getattr(args,"text",None) is not None:
            raise ValueError("lookup requires hybrid batch-prefill, token IDs, no adapter")
    if any(v is not None for v in adapter_fields) or adapter_gpu is not None:
        if any(v is None for v in adapter_fields) or args.backend not in ("hybrid","bundle-graph") or args.cmd=="inspect":
            raise ValueError("adapter requires directory, manifest SHA and RAM cap on hybrid or bundle-graph generation or serving")
        if args.backend=="bundle-graph":
            bounded_int(adapter_gpu,"adapter GPU cap",1,args.gpu_mib-1)
        elif adapter_gpu is not None:raise ValueError("adapter GPU cap requires bundle-graph")
        if not re.fullmatch(r"[0-9a-f]{64}",args.adapter_sha):raise ValueError("adapter manifest SHA")
        bounded_int(args.adapter_ram_mib,"adapter RAM budget",1,args.ram_mib-1)
        args.adapter_dir=Path(args.adapter_dir).resolve(strict=True)
        if not args.adapter_dir.is_dir():raise ValueError("adapter directory")
    if args.cmd != "inspect" and args.gpu_mib:
        if sys.platform != "win32" or args.nvrtc is None:
            raise ValueError("CUDA requires Windows and explicit --nvrtc DLL")
        args.nvrtc = Path(args.nvrtc).resolve(strict=True)
        model_identity(args.nvrtc)
    elif args.cmd != "inspect" and args.nvrtc is not None:
        raise ValueError("--nvrtc requires a positive GPU budget")
    if args.cmd != "inspect":
        pins=(getattr(args,"nvrtc_sha256",None),getattr(args,"nvrtc_builtins_sha256",None))
        if any(p is not None for p in pins) and (not args.gpu_mib or not all(isinstance(p,str) and re.fullmatch(r"[0-9a-f]{64}",p) for p in pins)):
            raise ValueError("both NVRTC and builtins SHA-256 pins require a GPU budget")


def placement_for(args, cfg, manifest):
    """Use exactly the existing engine contracts; graph adds one position scalar."""
    specs = manifest["tensors"]
    max_weight = max(r["bytes"] for r in specs.values())
    if args.backend in GPU_RESIDENT_BACKENDS:
        gpu_weights = sum(r["bytes"] for key, r in specs.items() if key != "embed")
        k = cfg.kv_heads * cfg.head_dim
        scratch = cfg.kv_bytes + 4 * (5*cfg.width + 2*k + 2*cfg.ffn + cfg.vocab)
        if args.backend in GRAPH_BACKENDS:
            scratch += 4
        if args.backend in ("token-graph","bundle-graph"):
            if specs["embed"]["kind"] not in ("q4_0", "q8_0", "f16", "f32"):
                raise ValueError("unsupported token-graph embedding format")
            gpu_weights += specs["embed"]["bytes"]
            scratch += 8
        if args.backend in ("aligned-q4", "token-graph", "bundle-graph"):
            max_weight = max(max_weight, max((2*r["bytes"] for key,r in specs.items() if key!="embed" and r["kind"]=="q4_0"),default=0))
        if max_weight > args.ram_mib*MIB:
            raise MemoryError("resident host staging cap")
        if gpu_weights + scratch > args.gpu_mib*MIB:
            raise MemoryError("resident full payload exceeds budget")
        return {"ram_weights": 0, "gpu_weights": gpu_weights, "disk_weights": 0 if args.backend in ("token-graph","bundle-graph") else specs["embed"]["bytes"],
                "host_staging_required": max_weight, "gpu_scratch": scratch}
    staging = max(r["bytes"] for key, r in specs.items()
                  if len(r["shape"]) == 2 and key != "embed") if args.stream_gpu else 0
    extra = (max_weight + 2*ALIGN + (max_weight if args.prefetch else 0)) if args.direct else 0
    if getattr(args,"pinned_io",False) or getattr(args,"prefer_pinned_io",False):extra=max(extra,2*align(max_weight+ALIGN))
    batch_extra=16*(max(cfg.width,cfg.ffn)+max(cfg.width,cfg.ffn,cfg.vocab)) if getattr(args,"q8_batch",False) else 0
    if batch_extra>=args.gpu_mib*MIB and batch_extra:raise MemoryError("Q8 batch scratch exceeds GPU cap")
    placement = quant_plan(cfg, manifest, args.ram_mib*MIB, args.gpu_mib*MIB-batch_extra,
                           staging=staging, extra_work=extra)
    result={k: v for k, v in asdict(placement).items() if k != "tiers"}
    if batch_extra:result["batch_scratch_bytes"]=batch_extra
    return result


def backend_classes(name):
    if name == "hybrid":
        from .warp_cuda import WarpCuda
        return WarpCuda, GGUFEngine
    if name == "resident":
        from .resident_cuda import ResidentCuda, ResidentGGUF
        return ResidentCuda, ResidentGGUF
    if name == "graph":
        from .graph_cuda import GraphCuda, GraphGGUF
        return GraphCuda, GraphGGUF
    if name == "native-half":
        from .native_half_cuda import NativeHalfGraphCuda
        from .graph_cuda import GraphGGUF
        return NativeHalfGraphCuda, GraphGGUF
    if name == "aligned-q4":
        from .aligned_q4_cuda import AlignedQ4GraphCuda
        from .graph_cuda import GraphGGUF
        return AlignedQ4GraphCuda, GraphGGUF
    if name == "token-graph":
        from .token_graph_cuda import TokenGraphCuda, TokenGraphGGUF
        return TokenGraphCuda, TokenGraphGGUF
    if name == "bundle-graph":
        from .bundle_graph_cuda import BundleGraphCuda, BundleGraphGGUF
        return BundleGraphCuda, BundleGraphGGUF
    raise ValueError("unknown backend")


def inspect_model(args):
    identity = model_identity(args.model)
    bound_header(args.model)
    cfg, manifest = describe(args.model, args.sha256, args.context)
    if identity != model_identity(args.model):
        raise ValueError("model changed during inspection")
    counts = {}
    unique_bytes = {}
    for spec in manifest["tensors"].values():
        kind = spec["kind"]
        counts[kind] = counts.get(kind, 0) + 1
        unique_bytes[spec["source"]] = spec["bytes"]
    out = {"architecture": manifest["architecture"], "config": asdict(cfg),
           "sha256": args.sha256, "file_bytes": identity[2],
           "unique_weight_bytes": sum(unique_bytes.values()), "mapped_tensor_counts": counts,
           "status": "header_and_artifact_verified", "backend": args.backend}
    if args.ram_mib is not None:
        out["placement"] = placement_for(args, cfg, manifest)
        out["placement_notice"] = "static payload estimate; not hardware admission or a benchmark"
    return out


def validate_tokens(payload, cfg):
    if not isinstance(payload, dict) or set(payload) != {"tokens", "max_new_tokens"}:
        raise ValueError("required fields: tokens, max_new_tokens; no other fields")
    prompt = payload["tokens"]
    count = bounded_int(payload["max_new_tokens"], "max_new_tokens", 1, MAX_OUTPUT)
    if not isinstance(prompt, list) or not 1 <= len(prompt) <= cfg.context:
        raise ValueError("tokens must be a nonempty array within context")
    if any(type(token) is not int or not 0 <= token < cfg.vocab for token in prompt):
        raise ValueError("token IDs outside vocabulary")
    if len(prompt) + count - 1 > cfg.context:
        raise ValueError("prompt and completion exceed context")
    return prompt, count


def parse_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("duplicate JSON field")
            result[k] = v
        return result

    def constant(_):
        raise ValueError("nonfinite JSON value")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


class LocalEngine:
    """Serialized requests on the process's owning thread (CUDA context safe)."""
    def __init__(self, args):
        self.args = args
        self.stack = ExitStack()
        self.failed = False
        self.identity = model_identity(args.model)
        self.engine = self.device = None
        self.tokenizer = None
        self.chat_template = None
        self._prefix_session=None;self._prefix_tokens=();self._prefix_pos=0
        started = time.monotonic()
        self.min_host_available = available_ram()
        if self.min_host_available < (args.ram_mib + args.reserve_ram_mib)*MIB + HOST_MARGIN:
            raise MemoryError("host budget plus physical reserve not available")
        try:
            bound_header(args.model)
            placement_args=args
            has_adapter=getattr(args,"adapter_dir",None) is not None
            if has_adapter:
                placement_args=argparse.Namespace(**vars(args))
                placement_args.ram_mib-=args.adapter_ram_mib
                if args.backend=="bundle-graph":placement_args.gpu_mib-=args.adapter_gpu_mib
            if args.backend in GPU_RESIDENT_BACKENDS:
                cfg, manifest = describe(args.model, args.sha256, args.context)
                placement_for(placement_args, cfg, manifest)
            driver_cls, engine_cls = backend_classes(args.backend)
            if getattr(args,"pinned_io",False) or getattr(args,"prefer_pinned_io",False):
                from .quant_cuda import QuantCuda
                from .general_pinned_borrowed_gguf import GeneralPinnedBorrowedGGUF
                driver_cls,engine_cls=QuantCuda,GeneralPinnedBorrowedGGUF
            if getattr(args,"q8_batch",False):
                from .q8_batch_cuda import Q8BatchCuda
                from .q8_batch_gguf import Q8BatchGGUF
                driver_cls,engine_cls=Q8BatchCuda,Q8BatchGGUF
                if getattr(args,"borrow_disk",False):
                    from .alternating_disk_gguf import AlternatingQ8GGUF
                    engine_cls=AlternatingQ8GGUF
            if has_adapter and args.backend=="bundle-graph":
                from .resident_adapter_cuda import ResidentAdapterCuda,ResidentAdapterGGUF
                driver_cls,engine_cls=ResidentAdapterCuda,ResidentAdapterGGUF
            if args.gpu_mib:
                pins=(getattr(args,"nvrtc_sha256",None),getattr(args,"nvrtc_builtins_sha256",None))
                if any(p is not None for p in pins):
                    from .nvrtc_pins import pinned_nvrtc
                    self.stack.enter_context(pinned_nvrtc(args.nvrtc,pins))
                self.device = self.stack.enter_context(driver_cls(args.nvrtc, max_bytes=args.gpu_mib*MIB,
                                                                  reserve_bytes=512*MIB))
                if self.device.driver_admission()["payload_cap"] < args.gpu_mib*MIB:
                    raise MemoryError("CUDA budget plus physical reserve not available")
            options = {"expected_sha": args.sha256, "context": args.context,
                       "ram_budget": args.ram_mib*MIB, "gpu": self.device}
            if args.backend == "hybrid":
                options.update(gpu_budget=args.gpu_mib*MIB, stream_gpu=args.stream_gpu,
                               direct=args.direct, prefetch=args.prefetch)
            if has_adapter:
                options.update(adapter_dir=args.adapter_dir,adapter_sha=args.adapter_sha,
                               adapter_ram_budget=args.adapter_ram_mib*MIB)
                if args.backend=="hybrid":
                    from .adapter_gguf import AdapterGGUFEngine
                    engine_cls=AdapterGGUFEngine
                else:options["adapter_gpu_budget"]=args.adapter_gpu_mib*MIB
            self.engine = self.stack.enter_context(engine_cls(args.model, **options))
            if getattr(args,"pinned_io",False) or getattr(args,"prefer_pinned_io",False):
                # Explicit mode fails closed. Desktop selection may fall back only after
                # all registered pages have been released, with unchanged accounting.
                try:self.engine.enable_pin(1024*MIB)
                except (MemoryError,RuntimeError,OSError,AttributeError):
                    if not getattr(args,"prefer_pinned_io",False) or self.engine.pinned:raise
            self.placement = placement_for(placement_args, self.engine.cfg, self.engine.manifest)
            if args.backend in GPU_RESIDENT_BACKENDS:
                extra=getattr(self.engine,"adapter_bytes",0)+getattr(self.engine,"adapter_scratch",0)
                if self.device.used != self.placement["gpu_weights"] + self.placement["gpu_scratch"] + extra:
                    raise RuntimeError("actual resident GPU payload disagrees with placement")
            else:
                actual = {k: v for k, v in asdict(self.engine.plan).items() if k != "tiers"}
                if getattr(args,"q8_batch",False):
                    actual["batch_scratch_bytes"]=self.engine.batch_scratch_bytes
                if actual != self.placement:
                    raise RuntimeError("actual hybrid placement disagrees with estimate")
            self.guard()
            from .chat_contract import detect_template,encode_yi
            self.chat_template=detect_template(args.model)
            if self.chat_template:
                try:encode_yi(self.text_tokenizer(),[{"role":"user","content":"test"}])
                except ValueError:self.chat_template=None
            self.loaded_at=int(time.time())
            self.guard()
        except BaseException:
            self.stack.close()
            raise
        self.setup_s = time.monotonic() - started

    def guard(self, deadline=None):
        canceled=getattr(self.args,"desktop_stop",None)
        if canceled is not None and canceled.is_set():raise RequestDeadline("desktop engine stopping")
        available = available_ram()
        self.min_host_available = min(self.min_host_available, available)
        if available < self.args.reserve_ram_mib*MIB:
            raise MemoryError("physical host reserve violated")
        if self.device is not None:
            self.device._admit()
        if model_identity(self.args.model) != self.identity:
            raise RuntimeError("model changed while loaded")
        if deadline is not None and time.monotonic() > deadline:
            raise RequestDeadline("generation deadline at token boundary")

    def generate(self, payload, *, stop_token=None, cache_session=None):
        if self.failed:
            raise RuntimeError("engine faulted; restart required")
        prompt, count = validate_tokens(payload, self.engine.cfg)
        if cache_session is not None and (not getattr(self.args,"prefix_cache",False) or not isinstance(cache_session,str) or not re.fullmatch(r"[0-9a-f]{32}",cache_session)):
            raise ValueError("prefix cache requires an enabled engine and a 32-digit session ID")
        if stop_token is not None and (type(stop_token) is not int or not 0<=stop_token<self.engine.cfg.vocab):
            raise ValueError("invalid stop token")
        engine = self.engine
        self.min_host_available = available_ram()
        # Windows Python 3.11 monotonic may have a coarse tick. Use the
        # high-resolution performance counter for durations, keep the
        # independent monotonic deadline clock.
        start = time.perf_counter()
        deadline = time.monotonic() + self.args.deadline_s
        hybrid = self.args.backend == "hybrid"
        token_only = getattr(self.args, "token_only", False)
        step = engine.step_token if token_only else engine.step
        bytes_before = engine.read_bytes if hybrid else None
        disk_before = engine.direct_reader.os_bytes if hybrid and engine.direct_reader is not None else None
        gpu_before = self.device.h2d if self.device is not None else None
        gpu_out_before = self.device.d2h if self.device is not None else None
        batch_before=getattr(engine,"batch_calls",0)
        reader=getattr(engine,"direct_reader",None)
        borrowed_before=getattr(reader,"borrowed_bytes",0);copied_before=getattr(reader,"copied_bytes",0)
        lookup=getattr(self.args,"lookup",False)
        if lookup and stop_token is not None:raise ValueError("lookup currently supports token IDs only")
        lookup_receipt=None;lookup_digest=None;shared=0;prefill_calls=0
        # Only the previous fully evaluated batch blocks in the SAME session and
        # immutable engine are reusable. Every ordinary request or session change
        # invalidates the logical cache; no persistence or extra KV allocation.
        if cache_session is not None and cache_session==self._prefix_session and engine.pos==self._prefix_pos and not getattr(engine,"queue",None) and getattr(engine,"future",None) is None:
            for previous,current in zip(self._prefix_tokens,prompt):
                if previous!=current:break
                shared+=1
            shared=(min(shared,len(prompt)-1)//4)*4
        self._prefix_session=None;self._prefix_tokens=();self._prefix_pos=0
        try:
            self.guard(deadline)
            if lookup:
                from .speculative import generate_greedy,DecisionMemory
                v=generate_greedy(engine,prompt,count,memory=DecisionMemory(self.args.sha256,exploration_budget=0),
                    force_width=4,check=lambda:self.guard(deadline),trace_logits=False)
                tokens=v["tokens"];prefill=v["prefill_s"];decode=v["total_s"]-prefill;lookup_digest=v["logits_sha256"]
                lookup_receipt={"target_calls":v["target_calls"],"verification_calls":sum(d["width"]>1 for d in v["decisions"]),
                    "extra_accepted":sum(d["accepted"]-1 for d in v["decisions"])}
            else:
                if shared:engine.pos=shared
                else:engine.reset()
                for offset in range(shared, len(prompt), 4 if self.args.batch_prefill else 1):
                    prefill_calls+=1
                    self.guard(deadline)
                    if self.args.batch_prefill:
                        logits = engine.batch_step(prompt[offset:offset+4])[-1]
                    else:
                        logits = step(prompt[offset])
                    self.guard(deadline)
                prefill = time.perf_counter() - start
                tokens = []
                trace = hashlib.sha256()
                decode_start = time.perf_counter()
                for idx in range(count):
                    self.guard(deadline)
                    if token_only:
                        tokens.append(logits)
                    else:
                        trace.update(logits.tobytes())
                        tokens.append(int(logits.argmax()))
                    if stop_token is not None and tokens[-1]==stop_token:break
                    if idx + 1 < count:
                        logits = step(tokens[-1])
                        self.guard(deadline)
                decode = time.perf_counter() - decode_start
        except RequestDeadline:
            # Every check occurs outside a completed engine step. No in-flight
            # prefetch/weight mutation can survive this deadline interruption.
            engine.reset()
            raise
        except BaseException:
            self.failed = True
            raise
        elapsed = time.perf_counter() - start
        if cache_session is not None:
            self._prefix_session=cache_session;self._prefix_tokens=tuple(prompt[:len(prompt)//4*4]);self._prefix_pos=engine.pos
        # Resident and graph map precisely one encoded embedding row per step.
        # This is a logical extent, not observed physical cache/device IO.
        logical_bytes = (engine.read_bytes-bytes_before if hybrid else
                         engine.pos * (engine.manifest["tensors"]["embed"]["bytes"] // engine.cfg.vocab))
        if self.args.backend in ("token-graph","bundle-graph"):
            logical_bytes = 0
        return {"tokens": tokens, "model_sha256": self.args.sha256, "mode": "greedy_token_ids", "backend": self.args.backend,
                "prefix_cache_tokens":shared,"prefill_calls":prefill_calls, "logits_sha256": lookup_digest if lookup else (None if token_only else trace.hexdigest()), "lookup":lookup_receipt, "q8_batch_calls":getattr(engine,"batch_calls",0)-batch_before,"token_only": token_only, "setup_s": self.setup_s,
                "prefill_s": prefill, "decode_s": decode, "generation_s": elapsed,
                "tokens_per_generation_s": len(tokens)/elapsed if elapsed>0 else None,
                "post_prefill_tokens_per_s": (len(tokens)-1)/decode if len(tokens) > 1 and decode>0 else None,
                "host_available_min_mib": self.min_host_available/MIB,
                "logical_weight_read_bytes": logical_bytes,
                "logical_read_basis": "engine read counter" if hybrid else ("resident device embedding, zero request-time host reads" if self.args.backend in ("token-graph","bundle-graph") else "encoded embedding row extent multiplied by executed steps"),
                "uncached_read_bytes": engine.direct_reader.os_bytes-disk_before if disk_before is not None else None,
                "borrowed_disk_bytes":getattr(reader,"borrowed_bytes",0)-borrowed_before if (getattr(self.args,"borrow_disk",False) or getattr(self.args,"pinned_io",False) or getattr(self.args,"prefer_pinned_io",False)) else None,
                "copied_disk_bytes":getattr(reader,"copied_bytes",0)-copied_before if (getattr(self.args,"borrow_disk",False) or getattr(self.args,"pinned_io",False) or getattr(self.args,"prefer_pinned_io",False)) else None,
                "gpu_h2d_bytes": self.device.h2d-gpu_before if gpu_before is not None else None,
                "gpu_d2h_bytes": self.device.d2h-gpu_out_before if gpu_out_before is not None else None,
                "gpu_peak_payload_bytes": self.device.peak if self.device is not None else None,
                "placement": self.placement, "pinned_host_bytes":getattr(engine,"pinned_bytes",0),
                "adapter_manifest_sha256":getattr(self.args,"adapter_sha",None),
                "adapter_payload_bytes":getattr(engine,"adapter_bytes",0),
                "adapter_ram_cap_bytes":(getattr(self.args,"adapter_ram_mib",None) or 0)*MIB,
                "adapter_gpu_cap_bytes":(getattr(self.args,"adapter_gpu_mib",None) or 0)*MIB,
                "adapter_gpu_scratch_bytes":getattr(engine,"adapter_scratch",0)}

    def text_tokenizer(self):
        self.guard()
        if self.tokenizer is None:
            from .spm_tokenizer import SpmTokenizer
            t=SpmTokenizer.from_gguf(self.args.model)
            if len(t.pieces)!=self.engine.cfg.vocab:raise ValueError("tokenizer vocabulary mismatch")
            self.guard();self.tokenizer=t
        return self.tokenizer

    def generate_text(self,payload):
        if self.failed:raise RuntimeError("engine faulted; restart required")
        if getattr(self.args,"lookup",False):raise ValueError("lookup currently supports token IDs only")
        if not isinstance(payload,dict) or not {"text","max_new_tokens"}<=set(payload) or not set(payload)<={"text","max_new_tokens","cache_session"} or not isinstance(payload["text"],str) or not payload["text"]:
            raise ValueError("plain nonempty text request required")
        t=self.text_tokenizer()
        ids=t.encode(payload["text"])
        result=self.generate({"tokens":ids,"max_new_tokens":payload["max_new_tokens"]},stop_token=t.eos,cache_session=payload.get("cache_session"))
        result.update(mode="greedy_plain_text",text=t.decode(result["tokens"]),
            prompt_token_count=len(ids),stop_reason="eos" if result["tokens"][-1]==t.eos else "length")
        return result

    def models(self):
        return {"object":"list","data":[{"id":self.args.sha256,"object":"model","created":self.loaded_at,"owned_by":"local-neuraflux","chat_template":self.chat_template}]}

    def chat_completions(self,payload):
        from .chat_contract import YI_TEMPLATE_ID,validate_chat_request,neutralize_generated_markers
        if self.failed:raise RuntimeError("engine faulted; restart required")
        if self.chat_template!=YI_TEMPLATE_ID or getattr(self.args,"lookup",False):raise ValueError("model-specific chat template is not supported; use /v1/generate-text or token IDs")
        t=self.text_tokenizer();ids,count=validate_chat_request(payload,self.args.sha256,self.engine.cfg.context,t)
        result=self.generate({"tokens":ids,"max_new_tokens":count},stop_token=t.eos,cache_session=payload.get("cache_session"))
        output,neutralized=neutralize_generated_markers(t.decode(result["tokens"]));result["neutralized_control_delimiters"]=neutralized;finish="stop" if result["tokens"][-1]==t.eos else "length"
        return {"id":"chatcmpl-"+secrets.token_hex(12),"object":"chat.completion","created":int(time.time()),"model":self.args.sha256,
                "choices":[{"index":0,"message":{"role":"assistant","content":output},"finish_reason":finish}],
                "usage":{"prompt_tokens":len(ids),"completion_tokens":len(result["tokens"]),"total_tokens":len(ids)+len(result["tokens"])},"neuraflux":result}

    def close(self):
        self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class LocalServer(HTTPServer):
    allow_reuse_address = False
    request_queue_size = 1

    def __init__(self, port, engine, token, *, gui=False, desktop_private=False, journal=None, redis_url=""):
        super().__init__(("127.0.0.1", port), Handler)
        self.engine = engine
        self.token = token.encode("ascii")
        self.gui = gui
        self.desktop_private=desktop_private
        self.private_nonces={}
        from .exchange_journal import session_id
        self.journal=journal;self.redis_url=redis_url;self.history_id=session_id();self.projection_lock=threading.Lock()

    def enqueue_projection(self):
        if not self.redis_url or not self.projection_lock.acquire(blocking=False):return
        def relay():
            from .exchange_journal import redis_client,flush
            client=None
            try:
                client=redis_client(self.redis_url);flush(self.journal,client)
            except Exception:pass  # SQLite retains pending events; next exchange retries.
            finally:
                if client is not None:client.close()
                self.projection_lock.release()
        threading.Thread(target=relay,daemon=True).start()

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(5)
        return sock, address


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "Neuraflux-local"
    sys_version = ""

    def log_message(self, *_):
        # Do not log prompts, headers, credentials, or request URLs.
        return

    def reply(self, status, body):
        data = json.dumps(body, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        if getattr(self,"private_nonce",None):
            from .local_auth import RESPONSE_HEADER,response_proof
            self.send_header(RESPONSE_HEADER,response_proof(self.server.token,self.private_nonce,status,data))
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def local_host(self):
        return self.headers.get_all("Host") == [f"127.0.0.1:{self.server.server_address[1]}"]

    def authenticated(self, *, gui=False):
        origin = self.headers.get_all("Origin")
        local_origin = f"http://127.0.0.1:{self.server.server_address[1]}"
        # Browser access is confined to the separate explicit /gui routes.
        # The original API continues to reject all browser Origin headers.
        origin_ok = not origin if not gui else (origin == [local_origin] if self.command == "POST" else origin in (None, [local_origin]))
        if not self.local_host() or not origin_ok:
            self.reply(403, {"error": "local host required"})
            return False
        auth = self.headers.get_all("Authorization")
        self.private_nonce=None;self.private_body=None
        if len(auth or [])==1:
            if hmac.compare_digest(auth[0].encode("utf-8"), b"Bearer " + self.server.token):return True
            if self.server.desktop_private and origin is None:
                from .local_auth import verify_request
                proof=verify_request(self.server.token,self.command,self.path,auth[0],self.server.private_nonces)
                if proof:
                    self.private_nonce,self.private_body=proof;return True
        self.reply(401,{"error":"authentication required"});return False

    def gui_asset(self, name, mime):
        if not self.local_host() or self.headers.get_all("Origin") not in (None, [f"http://127.0.0.1:{self.server.server_address[1]}"]):
            self.reply(403, {"error": "local host required"})
            return
        payload = files("inference_engine").joinpath("gui", name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.close_connection = True

    def gui_status(self):
        runtime = self.server.engine
        if runtime.failed:
            self.reply(503, {"status": "faulted"})
            return
        args = runtime.args
        try:
            runtime.guard()
            host_available = available_ram()/MIB
        except (MemoryError, RuntimeError, OSError):
            self.reply(503, {"error": "hardware or model guard failed; restart or inspect the console"})
            return
        self.reply(200, {"status": "ready", "model": args.model.name, "model_sha256": args.sha256,
                         "backend": args.backend, "platform": sys.platform, "context": runtime.engine.cfg.context,
                         "vocabulary": runtime.engine.cfg.vocab, "max_output": MAX_OUTPUT, "max_body": MAX_BODY,
                         "ram_budget_mib": args.ram_mib, "host_reserve_mib": args.reserve_ram_mib,
                         "gpu_budget_mib": args.gpu_mib, "host_available_mib": host_available,
                         "gpu_peak_payload_bytes": runtime.device.peak if runtime.device is not None else None,
                         "deadline_s": args.deadline_s, "setup_s": runtime.setup_s, "chat_template": runtime.chat_template,
                         "text_enabled": not getattr(args, "lookup", False), "prefix_cache":getattr(args,"prefix_cache",False),"pinned_io":getattr(runtime.engine,"pinned_bytes",0)>0,"pinned_host_bytes":getattr(runtime.engine,"pinned_bytes",0), "placement": runtime.placement})

    def do_GET(self):
        if self.server.gui:
            assets = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/gui/": ("index.html", "text/html; charset=utf-8"),
                      "/gui/app.js": ("app.js", "text/javascript; charset=utf-8"),
                      "/gui/style.css": ("style.css", "text/css; charset=utf-8")}
            if self.path in assets:
                self.gui_asset(*assets[self.path])
                return
            if self.path == "/gui/status":
                if self.authenticated(gui=True):
                    self.gui_status()
                return
        if not self.authenticated():
            return
        if self.path == "/v1/history":
            if self.server.journal is None:self.reply(404,{"error":"local API history is disabled"});return
            try:
                client=None;source="sqlite"
                try:
                    if self.server.redis_url:
                        from .exchange_journal import redis_client
                        client=redis_client(self.server.redis_url);events,source=self.server.journal.recent_cached(client,kind="exchange")
                    else:events=self.server.journal.recent(5,kind="exchange")
                except Exception:events=self.server.journal.recent(5,kind="exchange")
                finally:
                    if client is not None:client.close()
                while len(json.dumps(events,ensure_ascii=True).encode())>1024*1024:events.pop(0)
                self.reply(200,{"events":events,"source":source})
            except Exception:self.reply(503,{"error":"local history unavailable"})
            return
        if self.path == "/v1/models":
            self.reply(503, {"status":"faulted"}) if self.server.engine.failed else self.reply(200,self.server.engine.models())
            return
        if self.path != "/health":
            self.reply(404, {"error": "route not found"})
        elif self.server.engine.failed:
            self.reply(503, {"status": "faulted"})
        else:
            try:self.server.engine.guard()
            except (MemoryError,RuntimeError,OSError):self.reply(503,{"status":"faulted","error":"model or hardware guard failed"});return
            self.reply(200, {"status": "ready", "mode": "greedy_token_ids", "backend": self.server.engine.args.backend})

    def do_POST(self):
        gui = self.server.gui and self.path in ("/gui/generate", "/gui/generate-text")
        if not self.authenticated(gui=gui):
            return
        if not gui and self.path not in ("/v1/generate","/v1/generate-text","/v1/chat/completions"):
            self.reply(404, {"error": "route not found"})
            return
        if self.headers.get_all("Content-Type") != ["application/json"] or self.headers.get("Transfer-Encoding") is not None:
            self.reply(415, {"error": "bounded application/json required"})
            return
        sizes = self.headers.get_all("Content-Length")
        if len(sizes or []) != 1 or not re.fullmatch(r"[0-9]{1,6}", sizes[0]):
            self.reply(411, {"error": "valid Content-Length required"})
            return
        size = int(sizes[0])
        if not 1 <= size <= MAX_BODY:
            self.reply(413, {"error": "request body too large or empty"})
            return
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("incomplete request body")
            if self.private_body is not None:
                from .local_auth import digest
                if not hmac.compare_digest(self.private_body,digest(raw)):
                    self.reply(401,{"error":"desktop request integrity failed"});return
            payload = parse_json(raw.decode("utf-8"))
            if self.path=="/v1/chat/completions":result=self.server.engine.chat_completions(payload)
            else:result = (self.server.engine.generate_text(payload) if self.path in ("/v1/generate-text", "/gui/generate-text") else self.server.engine.generate(payload))
        except (ValueError, UnicodeError, RecursionError, TimeoutError) as exc:
            if self.server.engine.failed:
                self.reply(503, {"error": "generation failed; restart required"})
            else:
                self.reply(400, {"error": {"message":str(exc),"type":"invalid_request_error"}} if self.path=="/v1/chat/completions" and type(exc) is ValueError else {"error": "invalid generation request"})
        except RequestDeadline:
            self.reply(408, {"error": "generation deadline exceeded"})
        except MemoryError:
            self.reply(503, {"error": "physical reserve unavailable; restart required"})
        except Exception:
            self.reply(503, {"error": "generation failed; restart required"})
        else:
            if self.server.journal is not None:
                # Store only authenticated successful requests, never transport headers.
                try:
                    self.server.journal.append(self.server.history_id,"exchange",{"route":self.path,"request":payload,"response":result},project=bool(self.server.redis_url))
                    recorded=True
                except Exception:recorded=False
                result=dict(result,history_recorded=recorded)
                if recorded and self.server.redis_url:
                    self.server.enqueue_projection();result["redis_projection"]="queued"
            self.reply(200, result)

    def do_OPTIONS(self):
        self.reply(405, {"error": "unsupported method"})


def parser():
    p = argparse.ArgumentParser(prog="neuraflux", description="Neuraflux local research engine (GGUF token IDs)")
    subs = p.add_subparsers(dest="cmd", required=True)
    subs.add_parser("gui-launch", help="open the optional desktop launcher (Tk requires a graphical desktop)")
    for cmd in ("inspect", "generate", "serve", "serve-batch"):
        sub = subs.add_parser(cmd)
        sub.add_argument("--model", required=True)
        sub.add_argument("--sha256", required=True)
        sub.add_argument("--context", type=int, default=128)
        sub.add_argument("--backend", choices=("hybrid", *GPU_RESIDENT_BACKENDS), default="hybrid")
        sub.add_argument("--ram-mib", type=int, required=cmd != "inspect")
        sub.add_argument("--gpu-mib", type=int, default=0)
        sub.add_argument("--stream-gpu", action="store_true")
        sub.add_argument("--direct", action="store_true")
        sub.add_argument("--prefetch", action="store_true")
        if cmd != "inspect":
            sub.add_argument("--adapter-dir",help="immutable local LoRA or magnitude adapter; hybrid or bundle-graph")
            sub.add_argument("--adapter-sha",help="required manifest SHA-256")
            sub.add_argument("--adapter-ram-mib",type=int,help="adapter cap included in total RAM budget")
            sub.add_argument("--adapter-gpu-mib",type=int,help="required for bundle-graph adapter; included in total GPU cap")
            sub.add_argument("--nvrtc")
            sub.add_argument("--nvrtc-sha256")
            sub.add_argument("--nvrtc-builtins-sha256")
            sub.add_argument("--reserve-ram-mib", type=int, default=4096)
            sub.add_argument("--deadline-s", type=int, default=120)
            sub.add_argument("--batch-prefill", action="store_true")
            sub.add_argument("--prefix-cache",action="store_true",help="Single explicit session: reuse full causal prefill blocks in existing KV; no persistence")
            sub.add_argument("--lookup",action="store_true",help="fixed greedy exact history lookup; hybrid batch-prefill token IDs only")
            sub.add_argument("--q8-batch",action="store_true",help="fused Q8 GPU matvec for two to four positions; explicit GPU scratch")
            sub.add_argument("--borrow-disk",action="store_true",help="two aligned borrowed read buffers; synchronous GPU consumption")
            sub.add_argument("--pinned-io",action="store_true",help="experimental pinned direct read slots (hybrid GPU streaming, explicit opt-in)")
            sub.add_argument("--prefer-pinned-io",action="store_true",help="try pinned slots; fall back to copied slots only after safe release")
            sub.add_argument("--token-only", action="store_true", help="token-graph or bundle-graph; omit full-logit digest, retain device finite/greedy checks")
    source=subs.choices["generate"].add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", help="JSON array of existing token IDs")
    source.add_argument("--text", help="ordinary raw text; supported Llama/SentencePiece vocabulary only")
    subs.choices["generate"].add_argument("--max-new-tokens", type=int, required=True)
    subs.choices["serve-batch"].add_argument("--port",type=int,default=8766)
    subs.choices["serve-batch"].add_argument("--parallel-slots",type=int,default=2)
    subs.choices["serve-batch"].add_argument("--pending-limit",type=int,default=8)
    subs.choices["serve-batch"].add_argument("--batch-window-ms",type=int,default=5)
    subs.choices["serve"].add_argument("--port", type=int, default=8765)
    subs.choices["serve"].add_argument("--desktop-ready",action="store_true",help=argparse.SUPPRESS)
    subs.choices["serve"].add_argument("--gui", action="store_true", help="enable the local browser interface (same model and token; no external access)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.cmd == "gui-launch":
        from .desktop_launcher import main as launch_gui
        return launch_gui()
    try:
        validate_options(args)
        if args.cmd == "inspect":
            print(json.dumps(inspect_model(args), allow_nan=False))
            return 0
        if args.cmd == "serve-batch":
            token=os.environ.get("NEURAFLUX_API_TOKEN","")
            if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}",token):
                raise ValueError("NEURAFLUX_API_TOKEN must be 32-128 URL-safe characters")
            from .continuous_api import serve_batch
            return serve_batch(args,token)
        if args.cmd == "serve":
            if args.desktop_ready:
                if args.port != 0:raise ValueError("desktop readiness requires child-owned ephemeral port")
            else:bounded_int(args.port, "port", 1024, 65535)
            token = os.environ.get("NEURAFLUX_API_TOKEN", "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
                raise ValueError("NEURAFLUX_API_TOKEN must be 32-128 URL-safe characters")
        else:
            if args.tokens is not None:
                if len(args.tokens.encode("utf-8")) > MAX_BODY:raise ValueError("token request too large")
                payload={"tokens":parse_json(args.tokens),"max_new_tokens":args.max_new_tokens}
            else:
                payload={"text":args.text,"max_new_tokens":args.max_new_tokens}
        holder={}
        if args.cmd=="serve" and args.desktop_ready:
            args.desktop_stop=threading.Event()
            def monitor_parent():
                try:sys.stdin.buffer.read(1)  # parent opens and holds this process-owned pipe
                finally:
                    args.desktop_stop.set()
                    server=holder.get("server")
                    if server is not None:server.shutdown()
            threading.Thread(target=monitor_parent,daemon=True).start()
        with LocalEngine(args) as runtime:
            if args.cmd == "generate":
                print(json.dumps(runtime.generate_text(payload) if args.text is not None else runtime.generate(payload), allow_nan=False))
            else:
                from .exchange_journal import Journal
                history_path="" if args.desktop_ready else os.environ.get("NEURAFLUX_API_HISTORY_DB", "")
                journal=Journal(history_path) if history_path else None
                with LocalServer(args.port, runtime, token, gui=args.gui, desktop_private=args.desktop_ready,journal=journal,redis_url=os.environ.get("NEURAFLUX_REDIS_URL", "")) as server:
                    actual_port=server.server_address[1]
                    if args.desktop_ready:
                        holder["server"]=server
                        if args.desktop_stop.is_set():return 0
                    if args.desktop_ready:print(json.dumps({"event":"ready","pid":os.getpid(),"port":actual_port,"model_sha256":args.sha256}),flush=True)
                    print(f"Neuraflux ready on http://127.0.0.1:{actual_port}", file=sys.stderr, flush=True)
                    if args.gui:
                        print(f"Open http://127.0.0.1:{actual_port}/gui/ in your browser. The token stays in the terminal environment.", file=sys.stderr, flush=True)
                    server.serve_forever()
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, MemoryError, KeyError) as exc:
        print(f"Neuraflux refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
