# Neuraflux

**Run models larger than your GPU. Use the whole machine, not just VRAM.**

Neuraflux is an experimental, independent local execution engine for GGUF language models. It allocates frozen quantized weights across GPU memory, system RAM and file-backed storage, and gives developers a direct CLI and authenticated local HTTP interface. No cloud API, no bundled model weights, no mandatory llama.cpp runtime.

## Why Neuraflux?

- Run an admitted model even when its quantized weights exceed VRAM.
- Explicit hardware budgets and physical-memory reserves instead of an opaque out-of-memory crash.
- Native adapter loading, without merging or duplicating the full base.
- Direct-file reads, prefetch and optional CUDA kernels for supported quantizations.
- Plain-text generation and token-ID requests, with strict architecture/tokenizer validation.

## What has been measured?

Research on a laptop with an RTX 2050 (4 GiB VRAM), Intel i5-11400H and 24 GiB asymmetric DDR4:

| Demonstration | Measured result |
| --- | --- |
| Yi 34B Q4 (19.47 GB) | Real trained first/last-layer LoRA adapter served on 4 GiB VRAM. All top-1 matches on reference positions; maximum logit difference 7.63e-6. |
| OpenLLaMA 13B Q8 (13.83 GB) | Real trained first/last-layer LoRA adapter served by Neuraflux. Exact top-1 across the two reference positions; maximum logit difference 1.24e-5. |
| Mistral 7B Q8 | Loaded and served across GPU, RAM and disk. |
| TinyLlama Q4 | Local GPU inference and controlled exact-output experiments. |

The companion NeuraVium research integration has separately demonstrated real LoRA optimization on 3B, 7B, 13B and 34B models, including full backward traversals. These are bounded technical pilots, not an assertion of training quality on every workload or general superiority over llama.cpp. This first public preview is the inference runtime; the experimental training integration is not bundled yet.

## Quick start

Python 3.15+ (3.15.3 stable recommended) and NumPy 2.6+ are required. The CUDA path currently uses the Windows NVIDIA driver and an externally supplied compatible NVRTC runtime; no NVIDIA redistributables are bundled.

```bash
pip install .
neuraflux inspect --model model.gguf --sha256 MODEL_SHA256 --context 128
neuraflux generate --model model.gguf --sha256 MODEL_SHA256 --ram-mib 2048 --text "Hello" --max-new-tokens 16
```

Replace MODEL_SHA256 with the published SHA-256 of your authorized GGUF artifact. Use memory budgets suitable for your machine. The runtime verifies the model and rejects unsupported geometry instead of guessing.

To start a local API on Windows PowerShell:

```powershell
$env:NEURAFLUX_API_TOKEN = '<your-random-32-or-more-character-token>'
neuraflux serve --model model.gguf --sha256 MODEL_SHA256 --ram-mib 2048 --port 8765
```

```bash
curl -H "Authorization: Bearer YOUR_TOKEN" -H "Content-Type: application/json" -d '{"text":"Hello","max_new_tokens":16}' http://127.0.0.1:8765/v1/generate-text
```

Token-ID requests use POST /v1/generate with a JSON array under tokens; check GET /health using the same bearer token. This is a local HTTP interface, not yet an OpenAI-compatible multi-tenant production gateway. Keep it on loopback; do not expose directly on the Internet.

## Supported scope and limitations

Dense Llama-style RoPE/RMSNorm/SwiGLU architecture, including validated MHA and GQA configurations. GGUF Q4_0, Q8_0 and supported Q6_K/FP16 paths, subject to strict tensor, tokenizer and backend checks. Not all model families, quantization variants, chat templates or architectures are supported. Numerical parity and throughput are separate criteria. Long contexts and concurrent public serving need further qualification.

## Development

```bash
pip install numpy
PYTHONPATH=backend python -m unittest inference_engine.test_standalone inference_engine.test_spm_tokenizer_contract
python scripts/build_neuraflux_standalone.py neuraflux.pyz
```

Use the equivalent environment assignment on PowerShell. Tests use an invented tiny GGUF and do not download training data or model weights. Release builds are immutable and fingerprinted in SOURCE_MANIFEST.json.

## NeuraVium and Neuraflux

Neuraflux is the execution runtime. NeuraVium is the separate adaptive orchestration and training research system. Applications can use Neuraflux independently. We intend to publish reproducible benchmarks and versioned improvements without coupling the public runtime to the private orchestration layer.

## License

Apache License 2.0. Model weights and third-party runtimes remain subject to their own licenses. This repository does not redistribute those files.
