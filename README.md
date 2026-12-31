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

## Local Studio — Windows and Linux

**No web server commands needed for day-to-day use:** install Python 3.15 first, then download/extract this source checkout. On Windows, double-click `launch-neuraflux.cmd`. On Linux, run `./launch-neuraflux.sh` once (if necessary, make it executable with `chmod +x launch-neuraflux.sh`). To add a Linux application menu shortcut, use `./launch-neuraflux.sh --install-desktop` explicitly. The scripts verify Python >=3.15, create a dedicated `.venv-neuraflux` environment in this checkout, install the package and dependencies there, and start the desktop launcher. The first run may download Python packages from the configured package index; no admin rights, global PATH modification, automatic Python download, GPU driver or model download. Linux also needs the Tk binding built for Python 3.15 (distribution packages may only support their bundled Python). On headless systems, use the HTTP CLI instead.

If you installed the package yourself, use `neuraflux-gui` directly. On Windows a shortcut to the environment's `neuraflux-gui.exe` or `launch-neuraflux.cmd` provides convenient access. The included generic `neuraflux.desktop` can also be installed manually when that command is already on your Linux desktop session's PATH; the setup helper generates an absolute-path entry for its private environment.

1. Browse for an authorized local `.gguf` file. Paste its publisher's SHA-256, or use **Calculate** to pin the existing file (this does not certify its provenance).
2. Choose context and RAM budget. CPU-only hybrid mode is the default. Windows users with NVIDIA can select an explicit positive GPU budget and compatible NVRTC DLL; Linux is CPU-only in this release. The original memory reserves and validation are unchanged.
3. Click **Start local studio**. The launcher verifies and loads the model and opens the default browser automatically. Click **Copy access token** and paste it into the browser's connection form. No token is put in the URL or saved by the web UI. The clipboard remains under your control; clear it when finished.
4. Generate plain text or token IDs, inspect real throughput, and view the available host RAM and engine-tracked GPU payload. Each prompt is independent and uses greedy continuation; chat templates/multi-turn context are not implemented. Unsupported metrics say unavailable. Stop the engine or close the launcher when done. To change the model, stop and choose another GGUF.

The web GUI can also be enabled directly with the existing CLI (including `neuraflux.pyz`):

```bash
neuraflux serve --gui --model model.gguf --sha256 MODEL_SHA256 --ram-mib 2048 --port 8765
```

Open `http://127.0.0.1:8765/gui/` and use the same local bearer token. The optional interface is same-origin only, does not expose a file browser API, does not store prompts or tokens, and does not request external services. The original `/v1` API remains unchanged and continues to reject browser Origin headers. A GUI is included in the deterministic zip application; its desktop launcher is `python neuraflux.pyz gui-launch`. No installer, Python runtime, model, or NVIDIA redistributable is bundled.

## Supported scope and limitations

Dense Llama-style RoPE/RMSNorm/SwiGLU architecture, including validated MHA and GQA configurations. GGUF Q4_0, Q8_0 and supported Q6_K/FP16 paths, subject to strict tensor, tokenizer and backend checks. Not all model families, quantization variants, chat templates or architectures are supported. Numerical parity and throughput are separate criteria. Long contexts and concurrent public serving need further qualification.

## Development

```bash
pip install numpy
PYTHONPATH=backend python -m unittest inference_engine.test_standalone inference_engine.test_spm_tokenizer_contract inference_engine.test_gui
python scripts/build_neuraflux_standalone.py neuraflux.pyz
```

Use the equivalent environment assignment on PowerShell. Tests use an invented tiny GGUF and do not download training data or model weights. On a machine with Chromium, run `node scripts/test_gui_browser.mjs /path/to/python /path/to/chromium` from the repository root for the optional real-browser acceptance (Node 24+, no extra JavaScript dependency). Release builds are immutable and fingerprinted in SOURCE_MANIFEST.json.

## NeuraVium and Neuraflux

Neuraflux is the execution runtime. NeuraVium is the separate adaptive orchestration and training research system. Applications can use Neuraflux independently. We intend to publish reproducible benchmarks and versioned improvements without coupling the public runtime to the private orchestration layer.

## License

Apache License 2.0. Model weights and third-party runtimes remain subject to their own licenses. This repository does not redistribute those files.
