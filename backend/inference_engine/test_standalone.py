"""Executable integration tests: deterministic invented GGUF, no real model/GPU."""
from collections import OrderedDict
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from inference_engine.gguf import mapping
from inference_engine.gguf_direct import GGUFEngine
from inference_engine.quant import encode
from inference_engine.runtime import Config
from inference_engine.standalone import MIB, LocalEngine, RequestDeadline, available_ram, backend_classes, parser, validate_options


BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent


def make_gguf(path, *, text_vocab=False, config=None, quant_kind="q8_0", yi_chat=False,mistral_chat=False,tiny_chat=False):
    """Independent serializer for a tiny original model, GGUF v3/Q8_0 and FP32."""
    if yi_chat or mistral_chat or tiny_chat:text_vocab=True
    cfg = config or Config(290 if yi_chat else (288 if text_vocab else 64), 32, 1, 4, 2, 64, 128 if yi_chat or mistral_chat or tiny_chat else 32)
    rng = np.random.default_rng(42)
    names = mapping(cfg)

    def n(fmt, value):
        return struct.pack("<" + fmt, value)

    def s(value):
        data = value.encode("utf-8")
        return n("Q", len(data)) + data

    md = OrderedDict([
        ("general.architecture", (8, s("llama"))),
        ("general.alignment", (4, n("I", 32))),
        ("llama.context_length", (4, n("I", cfg.context))),
        ("llama.embedding_length", (4, n("I", cfg.width))),
        ("llama.block_count", (4, n("I", cfg.layers))),
        ("llama.attention.head_count", (4, n("I", cfg.heads))),
        ("llama.attention.head_count_kv", (4, n("I", cfg.kv_heads))),
        ("llama.feed_forward_length", (4, n("I", cfg.ffn))),
        ("llama.rope.dimension_count", (4, n("I", cfg.head_dim))),
        ("llama.attention.layer_norm_rms_epsilon", (6, n("f", cfg.eps))),
        ("tokenizer.ggml.tokens", (9, n("I", 8) + n("Q", cfg.vocab) + b"".join(s(str(i)) for i in range(cfg.vocab)) )),
    ])
    if text_vocab:
        pieces=["<unk>","<s>","</s>"]+[f"<0x{i:02X}>" for i in range(256)]
        normal=["▁","H","e","l","o","He","Hel","Hell","Hello","▁Hello"]+[f"fixture{i}" for i in range(19)]
        pieces+=normal
        types=[2,3,3]+[6]*256+[1]*len(normal)
        scores=[0.0]*259+[float(i+1) for i in range(len(normal))]
        if yi_chat:
            pieces[6:6]=["<|im_start|>","<|im_end|>"];types[6:6]=[1,1];scores[6:6]=[0.0,0.0]
        assert len(pieces)==cfg.vocab
        md["tokenizer.ggml.model"]=(8,s("llama"))
        md["tokenizer.ggml.tokens"]=(9,n("I",8)+n("Q",cfg.vocab)+b"".join(s(v) for v in pieces))
        md["tokenizer.ggml.scores"]=(9,n("I",6)+n("Q",cfg.vocab)+b"".join(n("f",v) for v in scores))
        md["tokenizer.ggml.token_type"]=(9,n("I",5)+n("Q",cfg.vocab)+b"".join(n("i",v) for v in types))
        for name,value in (("bos_token_id",1),("eos_token_id",7 if yi_chat else 2),("unknown_token_id",0)):
            md["tokenizer.ggml."+name]=(4,n("I",value))
        if yi_chat:
            from .test_chat_contract import YI_TEMPLATE_FIXTURE
            md["tokenizer.chat_template"]=(8,s(YI_TEMPLATE_FIXTURE))
            md["tokenizer.ggml.add_bos_token"]=(7,n("?",False))
            md["tokenizer.ggml.add_eos_token"]=(7,n("?",False))
            md["tokenizer.ggml.add_space_prefix"]=(7,n("?",True))
        if mistral_chat:
            from .test_mistral_template import MISTRAL_TEMPLATE_FIXTURE
            md["tokenizer.chat_template"]=(8,s(MISTRAL_TEMPLATE_FIXTURE))
            md["tokenizer.ggml.add_bos_token"]=(7,n("?",True))
            md["tokenizer.ggml.add_eos_token"]=(7,n("?",False))
            md["tokenizer.ggml.add_space_prefix"]=(7,n("?",True))
        if tiny_chat:
            from .test_mistral_template import TINY_TEMPLATE_FIXTURE
            md["tokenizer.chat_template"]=(8,s(TINY_TEMPLATE_FIXTURE))
            md["tokenizer.ggml.add_bos_token"]=(7,n("?",True))
            md["tokenizer.ggml.add_eos_token"]=(7,n("?",False))
            md["tokenizer.ggml.add_space_prefix"]=(7,n("?",True))
    shapes = cfg.shapes()
    header = b"GGUF" + n("I", 3) + n("Q", len(shapes)) + n("Q", len(md))
    header += b"".join(s(k) + n("I", t) + v for k, (t, v) in md.items())
    data = b""
    for key, shape in shapes.items():
        if len(shape) == 1:
            weight = np.ones(shape, dtype="<f4").tobytes()
            kind = 0
        else:
            raw = rng.standard_normal(shape, dtype=np.float32) * np.float32(.075)
            weight = encode(raw, quant_kind).tobytes()
            kind = {"q8_0":8,"q4_0":2}[quant_kind]
        header += s(names[key]) + n("I", len(shape)) + b"".join(n("Q", d) for d in reversed(shape))
        header += n("I", kind) + n("Q", len(data))
        data += weight + b"\0" * (-len(weight) % 32)
    payload = header + b"\0" * (-len(header) % 32) + data
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


class StandaloneTest(unittest.TestCase):
    def setUp(self):
        # A concurrent benchmark may temporarily use the hardware. This suite is
        # tiny but still honors the physical floor instead of competing for RAM.
        if available_ram() < 4352*MIB:
            self.skipTest("physical host reserve unavailable")
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.model = self.dir / "synthetic.gguf"
        self.sha = make_gguf(self.model)
        self.base = ["--model", str(self.model), "--sha256", self.sha, "--context", "16", "--ram-mib", "8"]
        self.entry = [sys.executable, "-m", "inference_engine.standalone"]

    def tearDown(self):
        if hasattr(self, "tmp"):
            self.tmp.cleanup()

    def cli(self, command, *args, base=None, entry=None, cwd=BACKEND):
        return subprocess.run((entry or self.entry) + [command] + (self.base if base is None else base) + list(args),
                              cwd=cwd, capture_output=True, text=True, timeout=30)

    def generate_cli(self, *, entry=None, cwd=BACKEND):
        result = self.cli("generate", "--tokens", "[1,2,7]", "--max-new-tokens", "4", "--batch-prefill", entry=entry, cwd=cwd)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_pinned_io_requires_explicit_hybrid_direct_gpu(self):
        opts=["--tokens","[1]","--max-new-tokens","1","--pinned-io"]
        self.assertEqual(self.cli("generate",*opts).returncode,2)
        self.assertEqual(self.cli("generate",*opts,"--direct","--prefetch").returncode,2)

    def test_explicit_lookup_digest_and_refusal(self):
        opts=["--tokens","[1,2,7,1,2,7]","--max-new-tokens","4","--batch-prefill"]
        a=self.cli("generate",*opts)
        b=self.cli("generate",*opts,"--lookup")
        self.assertEqual(a.returncode,0,a.stderr);self.assertEqual(b.returncode,0,b.stderr)
        aa,bb=json.loads(a.stdout),json.loads(b.stdout)
        self.assertEqual(aa["tokens"],bb["tokens"])
        self.assertEqual(aa["logits_sha256"],bb["logits_sha256"])
        self.assertIsNone(aa["lookup"]);self.assertIsInstance(bb["lookup"]["target_calls"],int)
        self.assertEqual(self.cli("generate","--tokens","[1]","--max-new-tokens","1","--lookup").returncode,2)
        self.assertEqual(self.cli("generate","--text","hello","--max-new-tokens","1","--lookup","--batch-prefill").returncode,2)

    def test_inspection_and_generation_entrypoint(self):
        result = self.cli("inspect")
        self.assertEqual(result.returncode, 0, result.stderr)
        info = json.loads(result.stdout)
        self.assertEqual(info["sha256"], self.sha)
        self.assertEqual(info["mapped_tensor_counts"], {"q8_0": 9, "f32": 3})
        self.assertEqual(info["placement"]["disk_weights"], 0)
        actual = self.generate_cli()
        with GGUFEngine(self.model, expected_sha=self.sha, context=16, ram_budget=8*MIB) as engine:
            tokens, logits, _ = engine.generate([1, 2, 7], 4)
        self.assertEqual(actual["tokens"], tokens)
        self.assertEqual(actual["logits_sha256"], hashlib.sha256(logits.tobytes()).hexdigest())

    def test_wrong_hash_and_invalid_tokens(self):
        wrong = self.base.copy()
        wrong[3] = "0" * 64
        result = self.cli("inspect", base=wrong)
        self.assertEqual(result.returncode, 2)
        self.assertIn("artifact SHA", result.stderr)
        result = self.cli("generate", "--tokens", "[true]", "--max-new-tokens", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("token IDs outside vocabulary", result.stderr)

    def test_budget_and_deadline(self):
        args = parser().parse_args(["generate"] + self.base + ["--tokens", "[1]", "--max-new-tokens", "1"])
        validate_options(args)
        with patch("inference_engine.standalone.available_ram", return_value=4096*MIB):
            with self.assertRaises(MemoryError):
                LocalEngine(args)
        with LocalEngine(args) as runtime:
            with patch.object(runtime, "guard", side_effect=RequestDeadline("test deadline")):
                with self.assertRaises(RequestDeadline):
                    runtime.generate({"tokens": [1], "max_new_tokens": 1})
            self.assertFalse(runtime.failed)
            self.assertEqual(len(runtime.generate({"tokens": [1], "max_new_tokens": 1})["tokens"]), 1)

    def test_sub_tick_duration_is_unknown_rate_not_fault(self):
        args = parser().parse_args(["generate"] + self.base + ["--tokens", "[1]", "--max-new-tokens", "1"])
        validate_options(args)
        with LocalEngine(args) as runtime:
            with patch("inference_engine.standalone.time.perf_counter",return_value=1.0):
                result=runtime.generate({"tokens":[1],"max_new_tokens":1})
            self.assertEqual(len(result["tokens"]),1)
            self.assertEqual(result["generation_s"],0)
            self.assertIsNone(result["tokens_per_generation_s"])
            self.assertFalse(runtime.failed)

    def test_malformed_header_and_changed_weight_file_fail_closed(self):
        body = bytearray(self.model.read_bytes())
        offset = body.index(b"llama.block_count") + len(b"llama.block_count") + 4
        body[offset:offset+4] = struct.pack("<I", 2**32-1)
        malformed = self.dir / "malformed.gguf"
        malformed.write_bytes(body)
        base = self.base.copy()
        base[1], base[3] = str(malformed), hashlib.sha256(body).hexdigest()
        result = self.cli("inspect", base=base)
        self.assertEqual(result.returncode, 2)
        self.assertIn("block count", result.stderr)
        args = parser().parse_args(["generate"] + self.base + ["--tokens", "[1]", "--max-new-tokens", "1"])
        validate_options(args)
        with LocalEngine(args) as runtime:
            with self.model.open("ab") as changed:
                changed.write(b"\0")
            with self.assertRaisesRegex(RuntimeError, "model changed"):
                runtime.generate({"tokens": [1], "max_new_tokens": 1})
            self.assertTrue(runtime.failed)

    def test_explicit_resident_graph_and_half_static_admission(self):
        plans = {}
        expected_classes = {"resident": ("ResidentCuda", "ResidentGGUF"),
                            "graph": ("GraphCuda", "GraphGGUF"),
                            "native-half": ("NativeHalfGraphCuda", "GraphGGUF"),
                            "aligned-q4": ("AlignedQ4GraphCuda", "GraphGGUF"),
                            "token-graph": ("TokenGraphCuda", "TokenGraphGGUF"),
                            "bundle-graph": ("BundleGraphCuda", "BundleGraphGGUF")}
        for name, classes in expected_classes.items():
            self.assertEqual(tuple(cls.__name__ for cls in backend_classes(name)), classes)
            result = self.cli("inspect", "--backend", name, "--gpu-mib", "8")
            self.assertEqual(result.returncode, 0, result.stderr)
            info = json.loads(result.stdout)
            self.assertEqual(info["backend"], name)
            plans[name] = info["placement"]
            self.assertGreater(plans[name]["gpu_weights"], 0)
            if name in ("token-graph","bundle-graph"):self.assertEqual(plans[name]["disk_weights"],0)
            else:self.assertGreater(plans[name]["disk_weights"],0)
            self.assertEqual(plans[name]["ram_weights"], 0)
            self.assertLess(plans[name]["gpu_weights"] + plans[name]["gpu_scratch"], 8*MIB)
            fail = self.cli("generate", "--backend", name, "--tokens", "[1]", "--max-new-tokens", "1")
            self.assertEqual(fail.returncode, 2)
            self.assertIn("positive GPU", fail.stderr)
            fail = self.cli("inspect", "--backend", name, "--gpu-mib", "8", "--direct")
            self.assertEqual(fail.returncode, 2)
            self.assertIn("do not support hybrid", fail.stderr)
        self.assertEqual(plans["graph"]["gpu_scratch"], plans["resident"]["gpu_scratch"] + 4)
        self.assertEqual(plans["graph"], plans["native-half"])
        self.assertEqual(plans["token-graph"]["gpu_scratch"],plans["graph"]["gpu_scratch"]+8)
        self.assertEqual(plans["token-graph"]["gpu_weights"],plans["graph"]["gpu_weights"]+plans["graph"]["disk_weights"])
        self.assertEqual(plans["bundle-graph"], plans["token-graph"])
        invalid=self.cli("generate","--token-only","--tokens","[1]","--max-new-tokens","1")
        self.assertEqual(invalid.returncode,2)
        self.assertIn("requires token-graph",invalid.stderr)

    def test_resident_receipt_contract_without_cuda(self):
        # Fake the driver, exercise the actual LocalEngine and reference CPU
        # tensor execution; no GPU DLL, device allocation or kernel is invoked.
        class FakeDriver:
            def __init__(self, path, *, max_bytes, reserve_bytes):
                self.capacity = max_bytes
                self.h2d = self.d2h = self.used = self.peak = 0
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def driver_admission(self): return {"payload_cap": self.capacity}
            def _admit(self): pass

        for name in ("resident", "graph", "native-half"):
            class FakeResident:
                def __init__(self, path, *, expected_sha, context, ram_budget, gpu):
                    self.cpu = GGUFEngine(path, expected_sha=expected_sha, context=context, ram_budget=ram_budget)
                    self.cfg, self.manifest, self.gpu = self.cpu.cfg, self.cpu.manifest, gpu
                    c = self.cfg
                    # Calculate allocation independently of the placement helper.
                    weights = sum(r["bytes"] for k, r in self.manifest["tensors"].items() if k != "embed")
                    vectors = 5*c.width + 2*c.kv_heads*c.head_dim + 2*c.ffn + c.vocab
                    gpu.used = gpu.peak = weights + 4*vectors + c.kv_bytes + (0 if name == "resident" else 4)
                    gpu.h2d = weights
                @property
                def pos(self): return self.cpu.pos
                def reset(self): self.cpu.reset()
                def step(self, token):
                    self.gpu.h2d += self.cfg.width*4 + (0 if name == "resident" else 4)
                    logits = self.cpu.step(token)
                    self.gpu.d2h += logits.nbytes
                    return logits
                def __enter__(self): return self
                def __exit__(self, *_): self.cpu.close()

            args = parser().parse_args(["generate"] + self.base + ["--backend", name, "--gpu-mib", "8", "--tokens", "[1]", "--max-new-tokens", "4"])
            args.model, args.nvrtc = self.model, self.dir / "mock-only.dll"
            with patch("inference_engine.standalone.backend_classes", return_value=(FakeDriver, FakeResident)) as choice:
                with LocalEngine(args) as runtime:
                    actual = runtime.generate({"tokens": [1, 2, 7], "max_new_tokens": 4})
                    self.assertEqual(actual["backend"], name)
                    self.assertEqual(actual["gpu_peak_payload_bytes"], actual["placement"]["gpu_weights"] + actual["placement"]["gpu_scratch"])
                    self.assertEqual(actual["gpu_d2h_bytes"], 6*64*4)
                    self.assertEqual(actual["gpu_h2d_bytes"], 6*(32*4 + (0 if name=="resident" else 4)))
                    self.assertEqual(actual["logical_weight_read_bytes"], 6*34)
                    self.assertIsNone(actual["uncached_read_bytes"])
                choice.assert_called_once_with(name)

    def test_text_entrypoint_and_eos(self):
        unsupported=self.cli("generate","--text","Hello","--max-new-tokens","1")
        self.assertEqual(unsupported.returncode,2)
        text_model=self.dir/"text.gguf"
        digest=make_gguf(text_model,text_vocab=True)
        base=["--model",str(text_model),"--sha256",digest,"--context","16","--ram-mib","8"]
        actual=self.cli("generate","--text","Hello","--max-new-tokens","4",base=base)
        self.assertEqual(actual.returncode,0,actual.stderr)
        row=json.loads(actual.stdout)
        self.assertEqual(row["mode"],"greedy_plain_text");self.assertIsInstance(row["text"],str)
        args=parser().parse_args(["generate",*base,"--text","Hello","--max-new-tokens","4"])
        validate_options(args)
        with LocalEngine(args) as runtime:
            initial=np.zeros(runtime.engine.cfg.vocab,np.float32);initial[2]=1
            with patch.object(runtime.engine,"step",return_value=initial) as step:
                out=runtime.generate_text({"text":"Hello","max_new_tokens":4})
                self.assertEqual(out["tokens"],[2]);self.assertEqual(out["stop_reason"],"eos")
                self.assertEqual(out["text"],"")
                self.assertEqual(step.call_count,out["prompt_token_count"])
            self.assertEqual(runtime.tokenizer.decode(runtime.tokenizer.encode("Hello"),strip_prefix=True),"Hello")
            with self.assertRaises(ValueError):runtime.generate_text({"text":"","max_new_tokens":1})
            with self.assertRaises(ValueError):runtime.generate_text({"text":"x"*8193,"max_new_tokens":1})
            with self.assertRaises(ValueError):runtime.generate_text({"text":"Hello","max_new_tokens":1,"system":"secret"})
        conflict=self.cli("generate","--text","Hello","--tokens","[1]","--max-new-tokens","1",base=base)
        self.assertEqual(conflict.returncode,2)

    def test_zipapp_isolated_and_reproducible(self):
        out1, out2 = self.dir / "one.pyz", self.dir / "two.pyz"
        builds = []
        for out in (out1, out2):
            builds.append(subprocess.run([sys.executable, str(ROOT / "scripts" / "build_neuraflux_standalone.py"), str(out)],
                                         cwd=self.dir, capture_output=True, text=True, timeout=30))
        self.assertTrue(all(b.returncode == 0 for b in builds), str(builds))
        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        with ZipFile(out1) as archive:
            self.assertNotIn("inference_engine/test_standalone.py", archive.namelist())
            self.assertEqual({name for name in archive.namelist() if not name.endswith(".py")},
                             {"inference_engine/gui/index.html", "inference_engine/gui/app.js", "inference_engine/gui/style.css", "inference_engine/gui/neuraflux-logo.png", "inference_engine/gui/neuraflux-logo.svg", "inference_engine/gui/neuraflux-logo.ico", "inference_engine/gui/neuraflux-wordmark.svg", "inference_engine/dual_13b_index.json", "inference_engine/yi34b_draft_runtime_pins.json", "inference_engine/yi34b_index.json"})
            import hashlib
            self.assertEqual(hashlib.sha256(archive.read("inference_engine/dual_13b_index.json")).hexdigest(), "f12cfb0fa30ba62ade424ab4109b64f133d327560c1448794f09602124a87d0e")
            self.assertIn("inference_engine/native_half_cuda.py", archive.namelist())
            self.assertIn("inference_engine/token_graph_cuda.py", archive.namelist())
            self.assertIn("inference_engine/bundle_graph_cuda.py", archive.namelist())
            self.assertIn("inference_engine/spm_tokenizer.py", archive.namelist())
        # No checkout on module search path, so this executes the packaged code.
        self.assertEqual(self.generate_cli()["tokens"], self.generate_cli(entry=[sys.executable, str(out1)], cwd=self.dir)["tokens"])

    def test_real_loopback_api_auth_limits_and_request_isolation(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        token = "x"*48
        env = dict(os.environ, NEURAFLUX_API_TOKEN=token)
        proc = subprocess.Popen(self.entry + ["serve"] + self.base + ["--port", str(port), "--batch-prefill"],
                                cwd=BACKEND, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        good = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}

        def request(method, path, body=None, headers=None):
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                client.request(method, path, body, headers or {})
                response = client.getresponse()
                return response.status, json.loads(response.read()), dict(response.getheaders())
            finally:
                client.close()

        try:
            started = False
            for _ in range(100):
                if proc.poll() is not None:
                    break
                try:
                    started = request("GET", "/health", headers=good)[0] == 200
                    if started:
                        break
                except OSError:
                    time.sleep(.05)
            self.assertTrue(started, "API did not start")
            self.assertEqual(request("GET", "/health")[0], 401)
            self.assertEqual(request("GET", "/health", headers={**good, "Host": "example.org"})[0], 403)
            self.assertEqual(request("GET", "/health", headers={**good, "Origin": "http://evil.invalid"})[0], 403)
            self.assertEqual(request("GET", "/unknown", headers=good)[0], 404)
            self.assertEqual(request("POST", "/v1/generate-text", '{"text":"Hello","max_new_tokens":1}', good)[0], 400)
            self.assertEqual(request("POST", "/v1/generate-text", '{"text":"Hello","max_new_tokens":1}')[0], 401)
            self.assertEqual(request("POST", "/v1/generate", '{"tokens":[true],"max_new_tokens":1}', good)[0], 400)
            self.assertEqual(request("POST", "/v1/generate", '{"tokens":[1],"tokens":[2],"max_new_tokens":1}', good)[0], 400)
            self.assertEqual(request("POST", "/v1/generate", '{"tokens":[1],"max_new_tokens":129}', good)[0], 400)
            self.assertEqual(request("POST", "/v1/generate", " " * (25*1024), good)[0], 413)
            self.assertEqual(request("POST", "/v1/generate", '{"tokens":[1],"max_new_tokens":1}', {**good, "Content-Type": "text/plain"})[0], 415)
            body = '{"tokens":[1,2,7],"max_new_tokens":4}'
            status, first, headers = request("POST", "/v1/generate", body, good)
            self.assertEqual(status, 200)
            self.assertEqual(headers["Cache-Control"], "no-store")
            self.assertNotIn("Access-Control-Allow-Origin", headers)
            self.assertEqual(request("POST", "/v1/generate", '{"tokens":[6,8],"max_new_tokens":2}', good)[0], 200)
            status, again, _ = request("POST", "/v1/generate", body, good)
            self.assertEqual(status, 200)
            self.assertEqual(first["tokens"], again["tokens"])
            self.assertEqual(first["logits_sha256"], again["logits_sha256"])
            self.assertEqual(first["tokens"], self.generate_cli()["tokens"])
        finally:
            proc.terminate()
            proc.communicate(timeout=10)


if __name__ == "__main__":
    unittest.main()

