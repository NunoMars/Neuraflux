"""Research-only causal Transformer runtime; no dependency on Magnitude or torch.
FP32 dense Llama-style block: RMSNorm, split-half RoPE, GQA, SwiGLU, KV cache.
Only explicit supported architecture/weight manifests are accepted. Disk tier
means file-backed reads, not proven device I/O (OS caching is permitted).
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import time
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Config:
    vocab: int
    width: int
    layers: int
    heads: int
    kv_heads: int
    ffn: int
    context: int
    rope_theta: float = 10000.0
    eps: float = 1e-5

    def __post_init__(self):
        if not all(type(v) is int and v > 0 for v in (
            self.vocab, self.width, self.layers, self.heads, self.kv_heads,
            self.ffn, self.context
        )):
            raise ValueError("invalid dimensions")
        if self.width % self.heads or self.heads % self.kv_heads or self.head_dim % 2:
            raise ValueError("unsupported head geometry")
        if not (math.isfinite(self.rope_theta) and self.rope_theta > 1
                and math.isfinite(self.eps) and self.eps > 0):
            raise ValueError("invalid normalization parameters")

    @property
    def head_dim(self):
        return self.width // self.heads

    def shapes(self):
        d, k, f = self.width, self.kv_heads * self.head_dim, self.ffn
        out = {"embed": (self.vocab, d)}
        for i in range(self.layers):
            for name, shape in {
                "attn_norm": (d,), "q": (d, d), "k": (k, d),
                "v": (k, d), "o": (d, d), "ffn_norm": (d,),
                "gate": (f, d), "up": (f, d), "down": (d, f)
            }.items():
                out[f"b{i}.{name}"] = shape
        out.update({"norm": (d,), "head": (self.vocab, d)})
        return out

    @property
    def kv_bytes(self):
        return 2 * self.layers * self.context * self.kv_heads * self.head_dim * 4


def write_fixture(root, cfg, seed=136):
    """Deterministic invented weights, no data / training; create new directory."""
    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(seed)
    spec = {}
    for key, shape in cfg.shapes().items():
        if len(shape) == 1:
            w = np.ones(shape, dtype=np.float32)
        else:
            w = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.35 / math.sqrt(shape[-1]))
        path = root / (key + ".npy")
        np.save(path, w, allow_pickle=False)
        spec[key] = {"shape": list(shape), "bytes": w.nbytes, "sha256": sha256(path)}
    manifest = {"schema": 1, "architecture": "dense_rope_gqa_swiglu_fp32",
                "config": vars(cfg), "origin": "synthetic_fixture", "seed": seed,
                "tensors": spec}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return manifest


def load_manifest(root):
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if m["schema"] != 1 or m["architecture"] != "dense_rope_gqa_swiglu_fp32":
        raise ValueError("unsupported architecture")
    cfg = Config(**m["config"])
    shapes = cfg.shapes()
    if set(m["tensors"]) != set(shapes):
        raise ValueError("tensor set mismatch")
    for key, shape in shapes.items():
        spec = m["tensors"][key]
        path = root / (key + ".npy")
        if path.is_symlink() or spec["shape"] != list(shape) or spec["bytes"] != math.prod(shape)*4:
            raise ValueError("invalid tensor contract")
        if sha256(path) != spec["sha256"]:
            raise ValueError("tensor integrity failure: " + key)
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.shape != shape or a.dtype != np.dtype("float32") or not a.flags.c_contiguous:
            raise ValueError("invalid tensor encoding: " + key)
        del a
    return cfg, m


@dataclass(frozen=True)
class Placement:
    tiers: dict
    ram_weights: int
    gpu_weights: int
    disk_weights: int
    host_working_upper: int
    gpu_scratch: int


def plan(cfg, ram_budget, gpu_budget, *, extra_working=0):
    """Deterministic capacity policy, not trained. Budget covers tensor payloads
    plus conservative host scratch & KV, not Python/driver/process overhead.
    GPU only used for matrices; CPU read embeddings/norms; disk as last tier.
    """
    if any(type(x) is not int or x < 0 for x in (ram_budget, gpu_budget, extra_working)):
        raise ValueError("invalid budgets")
    shapes = cfg.shapes()
    sizes = {k: math.prod(s)*4 for k, s in shapes.items()}
    # One staged full tensor and bounded activation workspace; disk and host share stage.
    host_working = cfg.kv_bytes + max(sizes.values()) + 4*(32*max(cfg.ffn, cfg.width, cfg.vocab) + 4*cfg.heads*cfg.context)
    gpu_scratch = 4*(max(cfg.ffn, cfg.width, cfg.vocab) + max(cfg.ffn, cfg.width))
    host_working += extra_working
    if ram_budget < host_working:
        raise MemoryError("insufficient host working budget")
    ram_left = ram_budget - host_working
    gpu_left = max(0, gpu_budget - gpu_scratch)
    tiers = {}
    for key, size in sizes.items():
        can_gpu = len(shapes[key]) == 2 and key != "embed"
        if can_gpu and size <= gpu_left and gpu_budget >= gpu_scratch:
            tiers[key] = "gpu"
            gpu_left -= size
        elif size <= ram_left:
            tiers[key] = "ram"
            ram_left -= size
        else:
            tiers[key] = "disk"
    footprint = {tier:sum(sizes[k] for k,v in tiers.items() if v == tier)
                 for tier in ("ram", "gpu", "disk")}
    return Placement(tiers, footprint["ram"], footprint["gpu"], footprint["disk"],
                     host_working, gpu_scratch if footprint["gpu"] else 0)


class Engine:
    """Single request at a time; tokens are integer IDs, no tokenizer yet."""
    def __init__(self, root, *, ram_budget, gpu_budget=0, gpu=None, selective_embed=False, reuse_cuda_scratch=False, packed_tier=None, extra_working=0):
        self.root = Path(root)
        self.cfg, self.manifest = load_manifest(root)
        self.plan = plan(self.cfg, ram_budget, gpu_budget, extra_working=extra_working)
        if self.plan.gpu_weights and gpu is None:
            raise ValueError("GPU plan requires a backend; no silent fallback")
        self.gpu = gpu
        self.packed_tier = packed_tier
        if packed_tier is not None:
            if not selective_embed: raise ValueError("packed tier requires selective embedding")
            required = 2*max(s["bytes"] for s in self.manifest["tensors"].values())+8192
            if extra_working < required: raise MemoryError("packed tier staging reserve")
            packed_tier.configure(self.plan)
        self.selective_embed = bool(selective_embed)
        self.reuse_cuda_scratch = bool(reuse_cuda_scratch)
        self.ram = {}
        self.device = {}
        self.read_bytes = 0
        self.disk_reads = 0
        self.cpu_ops = 0
        self.gpu_ops = 0
        self.closed = False
        c = self.cfg
        try:
            self.kv = np.zeros((2, c.layers, c.context, c.kv_heads, c.head_dim), dtype=np.float32)
            for key, tier in self.plan.tiers.items():
                if tier == "ram":
                    self.ram[key] = self._read(key)
                elif tier == "gpu":
                    a = self._read(key)
                    self.device[key] = gpu.upload(a)
                    del a
            if self.plan.gpu_weights and self.reuse_cuda_scratch:
                gpu.prepare_scratch(max(c.ffn,c.width), max(c.ffn,c.width,c.vocab))
            self.reset()
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            if self.gpu:
                for pointer in self.device.values():
                    self.gpu.free(pointer)
            self.device.clear()
            self.ram.clear()
            self.kv = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read(self, key):
        if self.packed_tier is not None and self.plan.tiers[key] == "disk":
            a = self.packed_tier.get(key)
            self.read_bytes += a.nbytes
            self.disk_reads += 1
            return a
        p = self.root / (key + ".npy")
        a = np.load(p, allow_pickle=False)
        self.read_bytes += a.nbytes
        self.disk_reads += 1
        return a

    def weight(self, key):
        if self.plan.tiers[key] == "ram":
            return self.ram[key]
        if self.plan.tiers[key] == "disk":
            return self._read(key)
        raise ValueError("GPU tensor must be used through matvec")

    def mv(self, key, v):
        if self.plan.tiers[key] == "gpu":
            self.gpu_ops += 1
            shape = self.cfg.shapes()[key]
            return self.gpu.matvec(self.device[key], shape, v)
        self.cpu_ops += 1
        return self.weight(key) @ v

    def reset(self):
        self.pos = 0  # old cache slots unreachable

    def rms(self, v, weight):
        return v * np.float32(1 / math.sqrt(float(np.mean(v*v)) + self.cfg.eps)) * weight

    def rope(self, v, pos):
        n = v.shape[-1] // 2
        freq = self.cfg.rope_theta ** (-np.arange(n, dtype=np.float32) / n)
        a = np.float32(pos)*freq
        x, y = v[..., :n], v[..., n:]
        return np.concatenate((x*np.cos(a)-y*np.sin(a), x*np.sin(a)+y*np.cos(a)), axis=-1)

    def project(self,keys,x):
        return tuple(self.mv(key,x) for key in keys)

    def step(self, token):
        if self.closed or type(token) is not int or not 0 <= token < self.cfg.vocab:
            raise ValueError("invalid token or closed engine")
        if self.pos >= self.cfg.context:
            raise ValueError("context exceeded")
        c, p = self.cfg, self.pos
        if self.packed_tier is not None: self.packed_tier.begin(token)
        if self.selective_embed and self.plan.tiers["embed"] == "disk":
            # Map only the token row, not the entire embedding table. Logical
            # byte accounting excludes OS page granularity and cache effects.
            if self.packed_tier is not None:
                v = np.array(self.packed_tier.get("embed", token), copy=True)
            else:
                mapping = np.load(self.root / "embed.npy", mmap_mode="r", allow_pickle=False)
                v = np.array(mapping[token], copy=True)
                del mapping
            self.read_bytes += v.nbytes
            self.disk_reads += 1
        else:
            v = self.weight("embed")[token].copy()
        for i in range(c.layers):
            prefix = f"b{i}."
            x = self.rms(v, self.weight(prefix+"attn_norm"))
            q0,k0,val0=self.project((prefix+"q",prefix+"k",prefix+"v"),x)
            q = self.rope(q0.reshape(c.heads, c.head_dim), p)
            k = self.rope(k0.reshape(c.kv_heads, c.head_dim), p)
            val = val0.reshape(c.kv_heads, c.head_dim)
            self.kv[0,i,p] = k
            self.kv[1,i,p] = val
            # Explicit groups: no repeated copies of cached KV heads.
            attended = np.empty_like(q)
            for h in range(c.heads):
                g = h // (c.heads // c.kv_heads)
                scores = (self.kv[0,i,:p+1,g] @ q[h]) * np.float32(c.head_dim**-0.5)
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                attended[h] = scores @ self.kv[1,i,:p+1,g]
            v += self.mv(prefix+"o", attended.reshape(-1))
            x = self.rms(v, self.weight(prefix+"ffn_norm"))
            gate,up=self.project((prefix+"gate",prefix+"up"),x)
            gate = gate / (1 + np.exp(-np.clip(gate, -80, 80)))
            v += self.mv(prefix+"down", gate*up)
        logits = self.mv("head", self.rms(v, self.weight("norm")))
        if not np.all(np.isfinite(logits)):
            raise FloatingPointError("invalid logits")
        if self.packed_tier is not None: self.packed_tier.end()
        self.pos += 1
        return logits

    def generate(self, prompt, count):
        if not prompt or type(count) is not int or count < 1 or len(prompt)+count-1 > self.cfg.context:
            raise ValueError("invalid generation length")
        self.reset()
        start = time.perf_counter()
        for token in prompt:
            logits = self.step(token)
        tokens, traces = [], []
        for j in range(count):
            traces.append(logits.copy())
            token = int(logits.argmax())
            tokens.append(token)
            if j+1 < count:
                logits = self.step(token)
        return tokens, np.array(traces), time.perf_counter()-start




