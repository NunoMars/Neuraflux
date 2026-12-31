"""Opt-in loopback token-ID API with bounded, owner-thread continuous batching.

HTTP threads only validate/queue requests and wait for private results. All
model initialization, guards, KV mutations, CUDA calls and cleanup belong to
the main thread. This is not a chat/text API, desktop or remote service.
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

from .continuous_batch import ContinuousGGUF,ContinuousQ8GGUF,ContinuousPinnedGGUF,ContinuousScheduler
from .standalone import (MIB,MAX_BODY,HOST_MARGIN,available_ram,bound_header,
                         bounded_int,model_identity,parse_json,validate_tokens)


def validate_batch_options(args):
    bounded_int(args.parallel_slots,"parallel slots",2,4)
    bounded_int(args.pending_limit,"total outstanding requests",args.parallel_slots,32)
    bounded_int(args.batch_window_ms,"idle admission window",0,50)
    bounded_int(args.port,"port",1024,65535)
    if args.backend!="hybrid" or any(getattr(args,k,False) for k in ("adapter_dir","adapter_sha","adapter_ram_mib","adapter_gpu_mib","prefix_cache","lookup","token_only","prefer_pinned_io")):
        raise ValueError("continuous API supports hybrid token IDs only: no adapters, prefix sharing, lookup or alternate layouts")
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
        self.identity=model_identity(args.model)
        try:
            if available_ram()<(args.ram_mib+args.reserve_ram_mib)*MIB+HOST_MARGIN:
                raise MemoryError("host budget plus physical reserve not available")
            bound_header(args.model)
            opts=dict(expected_sha=args.sha256,context=args.context,ram_budget=args.ram_mib*MIB,
                      streams=args.parallel_slots,pending_limit=args.pending_limit)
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
        except BaseException:
            self.stack.close();raise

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
        self.cv=threading.Condition()
        self.jobs={};self.pending=deque()
        self.stopped=False;self.faulted=False
        self.stats=dict(batch_steps=0,scheduled_rows=0,logical_weight_read_bytes=0,
                        uncached_read_bytes=None,max_live_slots_observed=0,multi_slot_steps=0)

    def enqueue(self,payload):
        prompt,count=validate_tokens(payload,self.cfg)
        with self.cv:
            if self.stopped or self.faulted:raise RuntimeError("batch engine unavailable")
            if len(self.jobs)>=self.limit:raise OverflowError("batch capacity reached")
            now=time.monotonic()
            job=Job(secrets.token_hex(16),tuple(prompt),count,now,now+self.deadline_s)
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

    def _finish_locked(self,job,status):
        if job.ident not in self.jobs:return
        if status=="completed" and not job.cancelled and time.monotonic()<job.deadline:
            elapsed=time.monotonic()-job.submitted
            job.result={"tokens":job.tokens,"model_sha256":self.sha,"mode":"greedy_token_ids",
                        "batch_mode":"continuous","logits_sha256":job.digest.hexdigest(),
                        "generation_s_including_queue":elapsed,"first_token_s_including_queue":job.first}
        elif status=="completed":status="timeout"
        job.status=status
        self.jobs.pop(job.ident);job.done.set()

    def close(self,*,faulted=False):
        with self.cv:
            self.stopped=True;self.faulted|=faulted
            for job in list(self.jobs.values()):self._finish_locked(job,"engine_error")
            self.pending.clear();self.cv.notify_all()

    def health(self):
        with self.cv:
            return dict(status="faulted" if self.faulted or self.stopped else "ready",
                        mode="continuous_token_ids",slots=self.slots,
                        outstanding_requests=len(self.jobs),capacity=self.limit,
                        model_sha256=self.sha,pinned_host_bytes=self.pinned_host_bytes,**self.stats)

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
                        while self.pending:
                            job=self.pending.popleft()
                            if job.ident not in self.jobs:continue
                            remaining=job.deadline-time.monotonic()
                            if remaining<=0:self._finish_locked(job,"timeout");continue
                            scheduler.submit(job.ident,job.prompt,job.count,timeout_s=remaining)
                    runtime.guard()
                    events=scheduler.tick()
                    runtime.guard()
                    if scheduler.failed:raise RuntimeError("shared batch kernel failed")
                    with self.cv:
                        for event in events:
                            job=self.jobs.get(event.request_id)
                            if job is None:continue
                            if event.status=="token":
                                if job.cancelled or time.monotonic()>=job.deadline:continue
                                if job.first is None:job.first=time.monotonic()-job.submitted
                                job.tokens.append(event.token);job.digest.update(event.logits.tobytes())
                            else:self._finish_locked(job,event.status)
                        reader=getattr(runtime.engine,"direct_reader",None)
                        self.stats.update(batch_steps=scheduler.batch_count,scheduled_rows=scheduler.rows_processed,
                                          logical_weight_read_bytes=runtime.engine.read_bytes,
                                          uncached_read_bytes=reader.os_bytes if reader else None,
                                          max_live_slots_observed=scheduler.max_active_seen,
                                          multi_slot_steps=scheduler.multi_slot_steps)
        except BaseException:
            self.close(faulted=True);raise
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
        if self.path!="/health":
            self.reply(404,{"error":"route not found"});return
        result=self.server.broker.health()
        self.reply(200 if result["status"]=="ready" else 503,result)

    def do_POST(self):
        if not self.authenticate():return
        if self.path!="/v1/batch/generate":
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
            job=self.server.broker.enqueue(payload)
        except (ValueError,UnicodeError,RecursionError,TimeoutError):
            self.reply(400,{"error":"invalid generation request"});return
        except OverflowError:
            self.reply(429,{"error":"batch capacity reached"});return
        except RuntimeError:
            self.reply(503,{"error":"batch engine unavailable"});return
        status,result=self.server.broker.wait(job)
        if status=="completed":self.reply(200,result)
        elif status=="timeout":self.reply(408,{"error":"request deadline exceeded"})
        else:self.reply(503,{"error":"generation failed; restart required"})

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
