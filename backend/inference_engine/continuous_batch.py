"""Continuous batching core with explicit independent KV slots.

An exclusive synchronous scheduler admits FIFO requests at token boundaries.
No cache affinity, prefix sharing, background workers or network service.
"""
from collections import deque
from dataclasses import dataclass
import math
import time
import numpy as np

from .independent_batch import IndependentQuantEngine, IndependentGGUF, IndependentQ8GGUF, IndependentBatchMixin
from .general_pinned_borrowed_gguf import GeneralPinnedBorrowedGGUF
from .packed import ALIGN,align

MAX_PENDING = 32
MAX_ROWS = 4


def batch_fault_code(exc):
    """Bounded diagnostic category; never stringify prompts or arbitrary exception data."""
    if isinstance(exc,MemoryError):
        message=str(exc).lower()
        if "cuda physical reserve" in message:return "gpu_reserve"
        if "cuda payload cap" in message:return "gpu_budget"
        if "physical host reserve" in message:return "host_reserve"
        return "memory_budget"
    if isinstance(exc,OSError):return "io_failure"
    if isinstance(exc,ValueError):return "invalid_engine_state"
    if isinstance(exc,RuntimeError):
        message=str(exc).lower()
        if "cuda" in message:return "cuda_failure"
        if "prefetch" in message:return "prefetch_failure"
        if "model changed" in message:return "model_changed"
    return "engine_failure"


class ContinuousQuantEngine(IndependentQuantEngine):
    """Fixed RAM reservation; only the validated CPU quantized path is enabled."""
    def __init__(self, *args, pending_limit=8, **kwargs):
        if type(pending_limit) is not int or not 1 <= pending_limit <= MAX_PENDING:
            raise ValueError("pending limit must be 1..32")
        if kwargs.get("gpu_budget", 0) != 0 or kwargs.get("gpu") is not None or kwargs.get("stream_gpu", False):
            raise ValueError("continuous batching currently supports CPU quantized engine only")
        self.pending_limit = pending_limit
        super().__init__(*args, **kwargs)

    def _plan(self, ram_budget, gpu_budget, extra_work):
        # Scheduler owns at most pending_limit input token sequences. Conservative
        # Python per-token/reference allowance, fixed metadata and four emitted
        # float32 logit copies. Returned events retained by callers are excluded.
        self.scheduler_extra_bytes = (1024**2 + self.pending_limit * self.cfg.context * 64
                                      + self.prefill_rows * self.cfg.vocab * 4)
        return super()._plan(ram_budget, gpu_budget, extra_work + self.scheduler_extra_bytes)


def scheduler_reservation(context,vocab,pending_limit,rows=MAX_ROWS):
    # Include bounded broker input, host-side token output/digests, temporary
    # HTTP request bodies and up to four copied logit rows.
    return (1024**2 + pending_limit*context*128
            + (pending_limit+4)*(24*1024*32+128*64+8192) + rows*vocab*4)


class ContinuousGGUF(IndependentGGUF):
    """CPU GGUF continuous scheduling; no GPU or direct-read mode."""
    def __init__(self,*args,pending_limit=8,**kwargs):
        if type(pending_limit) is not int or not 1<=pending_limit<=MAX_PENDING:
            raise ValueError("pending limit must be 1..32")
        if (kwargs.get("gpu") is not None or kwargs.get("gpu_budget",0)
                or any(kwargs.get(k,False) for k in ("stream_gpu","direct","prefetch"))):
            raise ValueError("CPU continuous path requires ordinary mapped GGUF")
        self.pending_limit=pending_limit
        super().__init__(*args,**kwargs)

    def _plan(self,ram_budget,gpu_budget,extra_work):
        self.scheduler_extra_bytes=scheduler_reservation(self.cfg.context,self.cfg.vocab,self.pending_limit,self.prefill_rows)
        return super()._plan(ram_budget,gpu_budget,extra_work+self.scheduler_extra_bytes)


class ContinuousQ8GGUF(IndependentQ8GGUF):
    """Explicit experimental Windows Q8 GPU streaming."""
    def __init__(self,*args,pending_limit=8,**kwargs):
        if type(pending_limit) is not int or not 1<=pending_limit<=MAX_PENDING:
            raise ValueError("pending limit must be 1..32")
        if not (kwargs.get("gpu") is not None and kwargs.get("gpu_budget",0)>0 and kwargs.get("direct") and kwargs.get("prefetch") and kwargs.get("stream_gpu")):
            raise ValueError("requires explicit direct/prefetch/stream GPU mode")
        self.pending_limit=pending_limit
        super().__init__(*args,**kwargs)

    def _describe(self,path,expected_sha,context):
        cfg,manifest=super()._describe(path,expected_sha,context)
        if any(len(r["shape"])==2 and r["kind"]!="q8_0" for r in manifest["tensors"].values()):
            raise ValueError("continuous CUDA path requires Q8_0 matrices")
        return cfg,manifest

    def _plan(self,ram_budget,gpu_budget,extra_work):
        self.scheduler_extra_bytes=scheduler_reservation(self.cfg.context,self.cfg.vocab,self.pending_limit,self.prefill_rows)
        return super()._plan(ram_budget,gpu_budget,extra_work+self.scheduler_extra_bytes)


class ContinuousPinnedGGUF(IndependentBatchMixin,GeneralPinnedBorrowedGGUF):
    """Explicit general-quant GPU path with budgeted pinned direct read slots."""
    def __init__(self,*args,pending_limit=8,**kwargs):
        if type(pending_limit) is not int or not 1<=pending_limit<=MAX_PENDING:
            raise ValueError("pending limit must be 1..32")
        if not (kwargs.get("gpu") is not None and kwargs.get("gpu_budget",0)>0 and kwargs.get("direct") and kwargs.get("prefetch") and kwargs.get("stream_gpu")):
            raise ValueError("requires explicit direct/prefetch/stream GPU mode")
        self.pending_limit=pending_limit
        super().__init__(*args,**kwargs)

    def _plan(self,ram_budget,gpu_budget,extra_work):
        largest=max(r["bytes"] for r in self.manifest["tensors"].values())
        self.scheduler_extra_bytes=scheduler_reservation(self.cfg.context,self.cfg.vocab,self.pending_limit,self.prefill_rows)
        return super()._plan(ram_budget,gpu_budget,max(extra_work,2*align(largest+ALIGN))+self.scheduler_extra_bytes)


@dataclass
class _Request:
    key: str
    prompt: tuple
    count: int
    stop: int | None
    deadline: float | None
    slot: int = -1
    consumed: int = 0
    generated: int = 0
    last: int | None = None


@dataclass(frozen=True)
class Event:
    request_id: str
    status: str
    token: int | None = None
    logits: np.ndarray | None = None


class ContinuousScheduler:
    """Single owner only: submit/cancel/tick/close must be serialized by caller.

    Each event carries one independently routed greedy token, or terminal status.
    No unbounded result/history storage: the caller consumes each tick's events.
    Cancellation cannot preempt a kernel, only take effect at batch boundaries.
    """
    def __init__(self, engine, *, clock=time.monotonic):
        if type(engine) not in (ContinuousQuantEngine,ContinuousGGUF,ContinuousQ8GGUF,ContinuousPinnedGGUF) or engine.closed:
            raise ValueError("a supported live continuous engine is required")
        self.engine = engine
        self.clock = clock
        self.pending = deque()
        self.active = {}
        self.requests = {}
        self.closed = False
        self.failed = False
        self.failure_code=None
        self.cursor = 0
        self.batch_count = 0
        self.rows_processed = 0
        self.max_active_seen = 0
        self.multi_slot_steps = 0
        engine.independent_begin()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def submit(self, request_id, prompt, max_new_tokens, *, stop_token=None, timeout_s=None):
        if self.closed or self.failed:
            raise RuntimeError("scheduler unavailable")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128 or request_id in self.requests:
            raise ValueError("invalid or duplicate active request ID")
        if len(self.requests) >= self.engine.pending_limit:
            raise OverflowError("request capacity reached")
        c = self.engine.cfg
        if not isinstance(prompt, (list, tuple)) or not 1 <= len(prompt) <= c.context:
            raise ValueError("invalid prompt")
        if type(max_new_tokens) is not int or max_new_tokens < 1 or len(prompt) + max_new_tokens - 1 > c.context:
            raise ValueError("generation exceeds context")
        if any(type(t) is not int or not 0 <= t < c.vocab for t in prompt):
            raise ValueError("invalid token")
        if stop_token is not None and (type(stop_token) is not int or not 0 <= stop_token < c.vocab):
            raise ValueError("invalid stop token")
        if timeout_s is not None and (type(timeout_s) not in (int,float) or not math.isfinite(timeout_s)
                                      or not 0 < timeout_s <= 3600):
            raise ValueError("timeout must be in (0,3600]")
        deadline = None if timeout_s is None else self.clock() + timeout_s
        request = _Request(request_id, tuple(prompt), max_new_tokens, stop_token, deadline)
        self.requests[request_id] = request
        self.pending.append(request)

    def _clear_slot(self, slot):
        self.engine.stream_caches[slot].fill(0)
        self.engine.stream_positions[slot] = 0

    def _finish(self, request, status):
        if request.slot >= 0:
            self._clear_slot(request.slot)
            del self.active[request.slot]
        else:
            self.pending.remove(request)
        del self.requests[request.key]
        return Event(request.key, status)

    def cancel(self, request_id):
        """Cancel only this request, immediately at the next caller boundary."""
        request = self.requests.get(request_id)
        return None if request is None else self._finish(request, "cancelled")

    def _expire(self):
        now = self.clock()
        return [self._finish(r, "timeout") for r in list(self.requests.values())
                if r.deadline is not None and now >= r.deadline]

    def _admit(self):
        for slot in range(self.engine.stream_count):
            if slot not in self.active and self.pending:
                request = self.pending.popleft()
                self._clear_slot(slot)
                request.slot = slot
                self.active[slot] = request

    def tick(self):
        """Run admitted causal rows; decode per slot plus fair prefill chunks."""
        if self.closed or self.failed:
            raise RuntimeError("scheduler unavailable")
        events = self._expire()
        self._admit()
        if not self.active:
            return events
        # First pass: one row per live slot so a new/long prefill cannot starve
        # an ongoing decode. Spare rows circulate among unfinished prompt slots.
        ordered = sorted(self.active, key=lambda s: (s-self.cursor) % self.engine.stream_count)
        rows = []
        allocated = dict.fromkeys(ordered, 0)
        for slot in ordered:
            r = self.active[slot]
            index = r.consumed
            token = r.prompt[index] if index < len(r.prompt) else r.last
            rows.append((slot, token, index < len(r.prompt)))
            allocated[slot] += 1
        while len(rows) < self.engine.prefill_rows:
            progressed = False
            for slot in ordered:
                r = self.active[slot]
                index = r.consumed + allocated[slot]
                if index < len(r.prompt):
                    rows.append((slot, r.prompt[index], True))
                    allocated[slot] += 1
                    progressed = True
                    if len(rows) == self.engine.prefill_rows:
                        break
            if not progressed:
                break
        self.cursor = (self.cursor + 1) % self.engine.stream_count
        try:
            logits = self.engine.independent_prefill([r[0] for r in rows], [r[1] for r in rows])
            if logits.shape != (len(rows),self.engine.cfg.vocab) or not np.isfinite(logits).all():
                raise RuntimeError("invalid batched logits")
            self.batch_count += 1
            self.rows_processed += len(rows)
            live=len({r[0] for r in rows})
            self.max_active_seen=max(self.max_active_seen,live)
            self.multi_slot_steps+=int(live>1)
        except Exception as exc:
            # Shared kernel failure is global, not an individual request
            # failure. Never continue from partially updated/poisoned KV.
            self.failed = True
            self.failure_code=batch_fault_code(exc)
            for r in list(self.requests.values()):
                events.append(self._finish(r, "engine_error"))
            return events
        # Post-kernel timeout discards only expired requests' outputs. Other
        # rows remain valid because each slot owns a disjoint causal KV cache.
        events.extend(self._expire())
        for (slot, _, prefill), row in zip(rows, logits):
            r = self.active.get(slot)
            if r is None:
                continue
            if prefill:
                r.consumed += 1
                if r.consumed < len(r.prompt):
                    continue
            token = int(row.argmax())
            r.last = token
            r.generated += 1
            events.append(Event(r.key, "token", token, row.copy()))
            if r.generated == r.count or token == r.stop:
                events.append(self._finish(r, "completed"))
        return events

    def close(self):
        if self.closed:
            return
        for r in list(self.requests.values()):
            self._finish(r, "cancelled")
        # A poisoned engine is not reusable even if its arrays were wiped.
        if not self.engine.stream_poisoned and not self.failed:
            self.engine.independent_end()
        else:
            self.engine.close()
        self.closed = True
