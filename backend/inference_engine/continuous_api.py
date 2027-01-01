"""Opt-in loopback token/text/recognized chat API with bounded continuous batching.

HTTP threads only validate/queue requests and wait for private results. All
model initialization, tokenization, decode, guards, KV mutations, CUDA calls
and cleanup belong to the main thread. This is not a remote/desktop service.
"""
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass,field
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
import re
import secrets
from socketserver import ThreadingMixIn
import sys
import threading
import time
from types import SimpleNamespace

from .continuous_batch import ContinuousGGUF,ContinuousQ8GGUF,ContinuousPinnedGGUF,ContinuousScheduler,batch_fault_code
from .gguf import parse
from .spm_tokenizer import SpmTokenizer
from .chat_contract import (SUPPORTED_CHAT_TEMPLATES,detect_template,encode_chat,
                            validate_chat_request,neutralize_for_template)
from .standalone import (MIB,MAX_BODY,HOST_MARGIN,available_ram,bound_header,
                         bounded_int,model_identity,parse_json,validate_tokens)


TOKEN_PATH="/v1/batch/generate"
TEXT_PATH="/v1/generate-text"
CHAT_PATH="/v1/chat/completions"
GENERATION_ROUTES=(TOKEN_PATH,TEXT_PATH,CHAT_PATH)


def validate_batch_options(args):
    bounded_int(args.parallel_slots,"parallel slots",2,4)
    if getattr(args,"prefill_rows",4) not in (4,8):raise ValueError("prefill rows must be 4 or 8")
    if getattr(args,"prefill_rows",4)==8 and args.gpu_mib and not getattr(args,"pinned_io",False):
        raise ValueError("8-row GPU prefill requires the general pinned matvec path")
    bounded_int(args.pending_limit,"total outstanding requests",args.parallel_slots,32)
    bounded_int(args.batch_window_ms,"idle admission window",0,50)
    bounded_int(args.port,"port",1024,65535)
    if args.backend!="hybrid" or any(getattr(args,k,False) for k in ("adapter_dir","adapter_sha","adapter_ram_mib","adapter_gpu_mib","prefix_cache","lookup","token_only","prefer_pinned_io","q8_batch","borrow_disk")):
        raise ValueError("continuous API supports hybrid greedy generation only: no adapters, prefix sharing, lookup or alternate layouts")
    if args.gpu_mib:
        if not (args.direct and args.prefetch and args.stream_gpu and args.nvrtc_sha256 and args.nvrtc_builtins_sha256):
            raise ValueError("continuous GPU requires Windows direct/prefetch/stream and pinned NVRTC plus builtins")
    elif any(getattr(args,k,False) for k in ("direct","prefetch","stream_gpu","q8_batch","borrow_disk","pinned_io")):
        raise ValueError("continuous CPU requires ordinary mapped GGUF")


class BatchRuntime:
    """Admission and guard contracts; the only caller is the engine owner."""
    def __init__(self,args):
        self.owner=threading.get_ident()
        self.args=args;self.stack=ExitStack();self.device=None
        self.tokenizer=None;self.chat_template=None;self.text_reason=None
        self.tokenizer_reserved_bytes=0;self.loaded_at=int(time.time())
        self.identity=model_identity(args.model)
        try:
            if available_ram()<(args.ram_mib+args.reserve_ram_mib)*MIB+HOST_MARGIN:
                raise MemoryError("host budget plus physical reserve not available")
            bound_header(args.model)
            self._prepare_tokenizer()
            opts=dict(expected_sha=args.sha256,context=args.context,
                      ram_budget=args.ram_mib*MIB-self.tokenizer_reserved_bytes,
                      streams=args.parallel_slots,pending_limit=args.pending_limit,prefill_rows=getattr(args,"prefill_rows",4))
            cls=ContinuousGGUF
            if args.gpu_mib:
                from .nvrtc_pins import pinned_nvrtc
                from .q8_batch_cuda import Q8BatchCuda
                self.stack.enter_context(pinned_nvrtc(args.nvrtc,(args.nvrtc_sha256,args.nvrtc_builtins_sha256)))
                driver=Q8BatchCuda;cls=ContinuousQ8GGUF
                if getattr(args,"pinned_io",False):
                    from .quant_cuda import QuantCuda
                    driver=QuantCuda;cls=ContinuousPinnedGGUF
                self.device=self.stack.enter_context(driver(args.nvrtc,max_bytes=args.gpu_mib*MIB,reserve_bytes=512*MIB))
                if self.device.driver_admission()["payload_cap"]<args.gpu_mib*MIB:
                    raise MemoryError("CUDA budget plus physical reserve not available")
                opts.update(gpu=self.device,gpu_budget=args.gpu_mib*MIB,direct=True,prefetch=True,stream_gpu=True)
            self.engine=self.stack.enter_context(cls(args.model,**opts))
            if getattr(args,"pinned_io",False):self.engine.enable_pin(1024*MIB)
            self.guard()
            if self.tokenizer is not None and len(self.tokenizer.pieces)!=self.engine.cfg.vocab:
                raise ValueError("tokenizer vocabulary mismatch")
            self.loaded_at=int(time.time())
        except BaseException:
            self.stack.close();raise

    def _prepare_tokenizer(self):
        # Parse bounded GGUF metadata only on the owner. The model SHA and
        # identity are verified by the engine before the listener starts.
        header=parse(self.args.model)
        vocab=header["metadata"].get("tokenizer.ggml.tokens",{}).get("count",0)
        if not 1<=vocab<=131072:
            self.text_reason="unsupported tokenizer vocabulary";return
        # Conservative reservation for retained Python metadata/lookup maps
        # and temporary encoding work; header bytes bound source strings.
        core=2*MIB+8*header["data_offset"]+512*vocab
        if core>=self.args.ram_mib*MIB:
            self.text_reason="tokenizer memory budget unavailable";return
        if available_ram()<(self.args.ram_mib+self.args.reserve_ram_mib)*MIB+HOST_MARGIN:
            raise MemoryError("host budget plus physical reserve not available")
        try:
            tokenizer=SpmTokenizer.from_gguf(self.args.model)
        except (ValueError,UnicodeError):
            self.text_reason="unsupported tokenizer";return
        # Per-request decoded text/JSON escaping are bounded by the maximum
        # piece length, up to 128 tokens and the bounded HTTP handler count.
        piece_bytes=max(len(p.encode("utf-8")) for p in tokenizer.pieces)
        output=(self.args.pending_limit+4)*(128*max(piece_bytes,4)*16+32*1024)
        reserved=core+output
        if reserved>=self.args.ram_mib*MIB:
            self.text_reason="tokenizer memory budget unavailable";return
        self.tokenizer=tokenizer
        self.tokenizer_reserved_bytes=reserved
        template=detect_template(self.args.model)
        if template in SUPPORTED_CHAT_TEMPLATES.values():
            try:encode_chat(tokenizer,[{"role":"user","content":"test"}],template)
            except ValueError:pass
            else:self.chat_template=template
        self.text_reason=None

    def prepare_request(self,job):
        # Tokenization/template render on owner only; never in HTTP handler.
        if threading.get_ident()!=self.owner:raise RuntimeError("batch runtime owner mismatch")
        if job.route==TOKEN_PATH:return
        t=self.tokenizer
        if t is None:raise ValueError("model tokenizer is not supported")
        payload=job.payload
        if job.route==TEXT_PATH:
            if (not isinstance(payload,dict) or set(payload)!={"text","max_new_tokens"}
                    or not isinstance(payload["text"],str) or not payload["text"]):
                raise ValueError("plain nonempty text request required; no cache_session")
            ids=t.encode(payload["text"])
            ids,count=validate_tokens({"tokens":ids,"max_new_tokens":payload["max_new_tokens"]},self.engine.cfg)
        elif job.route==CHAT_PATH:
            if self.chat_template not in SUPPORTED_CHAT_TEMPLATES.values():
                raise ValueError("model-specific chat template is not supported; use token IDs or plain text")
            if not isinstance(payload,dict) or "cache_session" in payload:
                raise ValueError("continuous chat does not support cache_session")
            ids,count=validate_chat_request(payload,self.args.sha256,self.engine.cfg.context,t,self.chat_template)
            ids,count=validate_tokens({"tokens":ids,"max_new_tokens":count},self.engine.cfg)
        else:raise ValueError("unsupported route")
        job.prompt=tuple(ids);job.count=count;job.stop_token=t.eos;job.payload=None

    def format_result(self,job):
        # Decode and model-specific output formatting also stay on owner.
        if threading.get_ident()!=self.owner:raise RuntimeError("batch runtime owner mismatch")
        result={"tokens":job.tokens,"model_sha256":self.args.sha256,"mode":"greedy_token_ids",
                "batch_mode":"continuous","logits_sha256":job.digest.hexdigest(),
                "generation_s_including_queue":time.monotonic()-job.submitted,
                "first_token_s_including_queue":job.first}
        if job.route==TOKEN_PATH:return result
        t=self.tokenizer
        if t is None:raise RuntimeError("tokenizer unavailable after request admission")
        finish="stop" if job.tokens[-1]==t.eos else "length"
        output=t.decode(job.tokens)
        if job.route==TEXT_PATH:
            result.update(mode="greedy_plain_text",text=output,prompt_token_count=len(job.prompt),
                          stop_reason="eos" if finish=="stop" else "length")
            return result
        output,neutralized=neutralize_for_template(output,self.chat_template)
        result["neutralized_control_delimiters"]=neutralized
        return {"id":"chatcmpl-"+secrets.token_hex(12),"object":"chat.completion",
                "created":int(time.time()),"model":self.args.sha256,
                "choices":[{"index":0,"message":{"role":"assistant","content":output},"finish_reason":finish}],
                "usage":{"prompt_tokens":len(job.prompt),"completion_tokens":len(job.tokens),
                         "total_tokens":len(job.prompt)+len(job.tokens)},"neuraflux":result}

    def guard(self):
        if threading.get_ident()!=self.owner:
            raise RuntimeError("batch runtime owner mismatch")
        if available_ram()<self.args.reserve_ram_mib*MIB:
            raise MemoryError("physical host reserve violated")
        if self.device is not None:self.device._admit()
        if model_identity(self.args.model)!=self.identity:
            raise RuntimeError("model changed while loaded")

    def __enter__(self):return self
    def __exit__(self,*exc):self.stack.close()


@dataclass
class Job:
    ident: str
    prompt: tuple
    count: int
    submitted: float
    deadline: float
    done: threading.Event=field(default_factory=threading.Event)
    digest: object=field(default_factory=hashlib.sha256)
    tokens: list=field(default_factory=list)
    first: float|None=None
    status: str|None=None
    result: dict|None=None
    cancelled: bool=False
    route: str=TOKEN_PATH
    payload: object=None
    stop_token: int|None=None


class Broker:
    """Thread-safe bounded submission/result mailbox, but one inference owner."""
    def __init__(self,runtime):
        self.runtime=runtime
        cfg=runtime.engine.cfg
        self.cfg=SimpleNamespace(context=cfg.context,vocab=cfg.vocab)
        self.sha=runtime.args.sha256
        self.pinned_host_bytes=getattr(runtime.engine,"pinned_bytes",0)
        self.limit=runtime.args.pending_limit
        self.deadline_s=runtime.args.deadline_s
        self.window=runtime.args.batch_window_ms/1000
        self.slots=runtime.args.parallel_slots
        self.text_enabled=getattr(runtime,"tokenizer",None) is not None
        self.chat_template=getattr(runtime,"chat_template",None)
        self.text_reason=getattr(runtime,"text_reason",None)
        self.tokenizer_reserved_bytes=getattr(runtime,"tokenizer_reserved_bytes",0)
        self.loaded_at=getattr(runtime,"loaded_at",int(time.time()))
        self.cv=threading.Condition()
        self.jobs={};self.pending=deque()
        self.stopped=False;self.faulted=False;self.fault_code=None
        self.stats=dict(batch_steps=0,scheduled_rows=0,logical_weight_read_bytes=0,
                        uncached_read_bytes=None,max_live_slots_observed=0,multi_slot_steps=0)

    def enqueue(self,payload,route=TOKEN_PATH):
        if route==TOKEN_PATH:
            prompt,count=validate_tokens(payload,self.cfg);payload=None
        elif route in (TEXT_PATH,CHAT_PATH):
            # Immutable capability snapshot only. Full validation/tokenization
            # awaits owner after bounded admission.
            if route==TEXT_PATH and not self.text_enabled:raise ValueError("model tokenizer is not supported")
            if route==CHAT_PATH and not self.chat_template:raise ValueError("model-specific chat template is not supported")
            if not isinstance(payload,dict):raise ValueError("JSON request object required")
            prompt,count=[],0
        else:raise ValueError("unsupported route")
        with self.cv:
            if self.stopped or self.faulted:raise RuntimeError("batch engine unavailable")
            if len(self.jobs)>=self.limit:raise OverflowError("batch capacity reached")
            now=time.monotonic()
            job=Job(secrets.token_hex(16),tuple(prompt),count,now,now+self.deadline_s,route=route,payload=payload)
            self.jobs[job.ident]=job;self.pending.append(job);self.cv.notify()
            return job

    def wait(self,job):
        # HTTP timeout includes queue time. Owner observes the cancellation at
        # the next safe kernel boundary, not by interrupting CUDA.
        job.done.wait(max(0,job.deadline-time.monotonic()))
        with self.cv:
            if job.status is None:
                job.cancelled=True;self.cv.notify()
                return "timeout",None
            return job.status,job.result

    def _finish_locked(self,job,status,result=None):
        if job.ident not in self.jobs:return
        if status in ("completed","invalid") and (job.cancelled or time.monotonic()>=job.deadline):
            status="timeout";result=None
        job.status=status;job.result=result;job.payload=None
        self.jobs.pop(job.ident);job.done.set()

    def close(self,*,faulted=False):
        with self.cv:
            self.stopped=True;self.faulted|=faulted
            for job in list(self.jobs.values()):self._finish_locked(job,"engine_error")
            self.pending.clear();self.cv.notify_all()

    def health(self):
        with self.cv:
            return dict(status="faulted" if self.faulted or self.stopped else "ready",
                        mode="continuous_token_ids",slots=self.slots,fault_code=self.fault_code,prefill_rows=getattr(self.runtime.args,"prefill_rows",4),
                        outstanding_requests=len(self.jobs),capacity=self.limit,
                        model_sha256=self.sha,pinned_host_bytes=self.pinned_host_bytes,text_enabled=self.text_enabled,
                        text_reason=self.text_reason,chat_template=self.chat_template,
                        tokenizer_reserved_bytes=self.tokenizer_reserved_bytes,
                        routes=[TOKEN_PATH]+([TEXT_PATH] if self.text_enabled else [])+
                               ([CHAT_PATH] if self.chat_template else []),**self.stats)

    def models(self):
        return {"object":"list","data":[{"id":self.sha,"object":"model","created":self.loaded_at,
                "owned_by":"local-neuraflux","chat_template":self.chat_template,
                "text_enabled":self.text_enabled,"batch_mode":"continuous"}]}

    def run(self):
        """Must run on the same thread that built runtime; no worker owns CUDA."""
        runtime=self.runtime
        if threading.get_ident()!=runtime.owner:raise RuntimeError("batch owner mismatch")
        try:
            with ContinuousScheduler(runtime.engine) as scheduler:
                while True:
                    with self.cv:
                        while not self.stopped and not self.jobs:
                            self.cv.wait()
                        if self.stopped:return
                        if not scheduler.requests and self.pending and self.window:
                            # Bounded coalescing only while idle. Notifications
                            # cannot lengthen this window.
                            until=time.monotonic()+self.window
                            while not self.stopped and len(self.jobs)<self.slots:
                                left=until-time.monotonic()
                                if left<=0:break
                                self.cv.wait(left)
                        if self.stopped:return
                        now=time.monotonic()
                        # Remove timed-out/cancelled jobs, including queued jobs
                        # not yet known to the scheduler. No new slot is reused
                        # until the owner clears its KV.
                        for job in list(self.jobs.values()):
                            if job.cancelled or now>=job.deadline:
                                if job.ident in scheduler.requests:scheduler.cancel(job.ident)
                                self._finish_locked(job,"timeout")
                        pending=list(self.pending);self.pending.clear()
                    # Tokenization may be relatively expensive; do not hold
                    # the HTTP mailbox lock while encoding/rendering.
                    for job in pending:
                        with self.cv:
                            if job.ident not in self.jobs:continue
                            if job.cancelled or time.monotonic()>=job.deadline:
                                self._finish_locked(job,"timeout");continue
                        if job.route!=TOKEN_PATH:
                            runtime.guard()
                            try:runtime.prepare_request(job)
                            except (ValueError,UnicodeError,RecursionError):
                                with self.cv:self._finish_locked(job,"invalid")
                                continue
                            runtime.guard()
                        with self.cv:
                            if job.ident not in self.jobs:continue
                            remaining=job.deadline-time.monotonic()
                            if remaining<=0 or job.cancelled:self._finish_locked(job,"timeout");continue
                            scheduler.submit(job.ident,job.prompt,job.count,stop_token=job.stop_token,timeout_s=remaining)
                    runtime.guard()
                    events=scheduler.tick()
                    runtime.guard()
                    if scheduler.failed:
                        self.fault_code=scheduler.failure_code or "engine_failure"
                        raise RuntimeError("shared batch kernel failed: "+self.fault_code)
                    with self.cv:
                        reader=getattr(runtime.engine,"direct_reader",None)
                        self.stats.update(batch_steps=scheduler.batch_count,scheduled_rows=scheduler.rows_processed,
                                          logical_weight_read_bytes=runtime.engine.read_bytes,
                                          uncached_read_bytes=reader.os_bytes if reader else None,
                                          max_live_slots_observed=scheduler.max_active_seen,
                                          multi_slot_steps=scheduler.multi_slot_steps)
                    for event in events:
                        with self.cv:
                            job=self.jobs.get(event.request_id)
                            if job is None:continue
                            if event.status=="token":
                                if job.cancelled or time.monotonic()>=job.deadline:continue
                                if job.first is None:job.first=time.monotonic()-job.submitted
                                job.tokens.append(event.token);job.digest.update(event.logits.tobytes())
                                continue
                            if event.status!="completed" or job.cancelled or time.monotonic()>=job.deadline:
                                self._finish_locked(job,event.status);continue
                        # Decode/JSON formatting is owner-only and outside the
                        # queue lock. A timeout racing decode is rechecked.
                        result=runtime.format_result(job)
                        with self.cv:self._finish_locked(job,"completed",result)
        except BaseException as exc:
            self.fault_code=self.fault_code or batch_fault_code(exc)
            self.close(faulted=True)
            if isinstance(exc,KeyboardInterrupt):raise
            raise RuntimeError("continuous service fault: "+self.fault_code) from None
        finally:
            self.close()


class BatchHandler(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.0"
    server_version="Neuraflux-batch"
    sys_version=""
    def log_message(self,*args):pass

    def reply(self,status,body):
        raw=json.dumps(body,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(raw)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Connection","close")
        self.end_headers();self.wfile.write(raw);self.close_connection=True

    def authenticate(self):
        if self.client_address[0]!="127.0.0.1" or self.headers.get_all("Host")!=[f"127.0.0.1:{self.server.server_address[1]}"] or self.headers.get_all("Origin") is not None:
            self.reply(403,{"error":"local host required"});return False
        auth=self.headers.get_all("Authorization")
        if len(auth or [])!=1 or not hmac.compare_digest(auth[0].encode("utf-8"),b"Bearer "+self.server.token):
            self.reply(401,{"error":"authentication required"});return False
        return True

    def do_GET(self):
        if not self.authenticate():return
        if self.path=="/v1/models":
            result=self.server.broker.health()
            if result["status"]!="ready":self.reply(503,{"status":"faulted"});return
            self.reply(200,self.server.broker.models());return
        if self.path!="/health":
            self.reply(404,{"error":"route not found"});return
        result=self.server.broker.health()
        self.reply(200 if result["status"]=="ready" else 503,result)

    def do_POST(self):
        if not self.authenticate():return
        if self.path not in GENERATION_ROUTES:
            self.reply(404,{"error":"route not found"});return
        if self.headers.get_all("Content-Type")!=["application/json"] or self.headers.get_all("Transfer-Encoding") is not None:
            self.reply(415,{"error":"JSON Content-Type and fixed length required"});return
        sizes=self.headers.get_all("Content-Length")
        if len(sizes or [])!=1 or not re.fullmatch(r"[0-9]{1,6}",sizes[0]):
            self.reply(411,{"error":"valid Content-Length required"});return
        size=int(sizes[0])
        if not 1<=size<=MAX_BODY:
            self.reply(413,{"error":"request body too large or empty"});return
        try:
            raw=self.rfile.read(size)
            if len(raw)!=size:raise ValueError("incomplete body")
            payload=parse_json(raw.decode("utf-8"))
            job=self.server.broker.enqueue(payload,self.path)
        except (ValueError,UnicodeError,RecursionError,TimeoutError):
            self.invalid();return
        except OverflowError:
            self.reply(429,{"error":"batch capacity reached"});return
        except RuntimeError:
            self.reply(503,{"error":"batch engine unavailable"});return
        status,result=self.server.broker.wait(job)
        if status=="completed":self.reply(200,result)
        elif status=="invalid":self.invalid()
        elif status=="timeout":self.reply(408,{"error":"request deadline exceeded"})
        else:self.reply(503,{"error":"generation failed; restart required","fault_code":self.server.broker.fault_code})

    def invalid(self):
        error={"message":"invalid or unsupported generation request","type":"invalid_request_error"} if self.path==CHAT_PATH else "invalid generation request"
        self.reply(400,{"error":error})

    def do_OPTIONS(self):self.reply(405,{"error":"unsupported method"})


class BatchServer(ThreadingMixIn,HTTPServer):
    """Bounded HTTP threads; the main thread alone invokes Broker.run()."""
    allow_reuse_address=False
    daemon_threads=True
    request_queue_size=8
    block_on_close=False
    def __init__(self,port,broker,token):
        self.broker=broker;self.token=token.encode("ascii")
        self.handlers=threading.BoundedSemaphore(broker.limit+4)
        super().__init__(("127.0.0.1",port),BatchHandler)

    def get_request(self):
        sock,peer=super().get_request()
        sock.settimeout(5)
        return sock,peer

    def process_request(self,request,client_address):
        if not self.handlers.acquire(blocking=False):
            # No handler/thread/request allocation under overload. Generic,
            # unauthenticated admission error contains no internal state.
            try:request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:pass
            self.shutdown_request(request);return
        try:super().process_request(request,client_address)
        except BaseException:self.handlers.release();raise

    def process_request_thread(self,request,client_address):
        try:super().process_request_thread(request,client_address)
        finally:self.handlers.release()

    def handle_error(self,request,client_address):
        # Never log request bodies, tokens or transport exception details.
        pass


def serve_batch(args,token):
    validate_batch_options(args)
    with BatchRuntime(args) as runtime:
        broker=Broker(runtime)
        with BatchServer(args.port,broker,token) as server:
            listener=threading.Thread(target=server.serve_forever,daemon=True,name="batch-http-listener")
            listener.start()
            print(f"Neuraflux batch ready on http://127.0.0.1:{server.server_address[1]}",file=sys.stderr,flush=True)
            try:broker.run()
            finally:
                broker.close()
                server.shutdown()
                listener.join()
    return 0
