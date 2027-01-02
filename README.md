<p align="center"><img src="backend/inference_engine/gui/neuraflux-logo.png" alt="Neuraflux logo" width="110"></p>

# Neuraflux

**Run models larger than your GPU. Use the whole machine, not just VRAM.**

Open source · Apache-2.0 · native desktop chat · local API

**[Download the desktop release](https://github.com/NunoMars/Neuraflux/releases)** · [Installation guide](docs/INSTALLERS.md) · [API](#local-api)

Neuraflux Local Studio is designed around one action: select a supported GGUF and chat. The application discovers hardware and chooses conservative settings for you. No command line is required for the packaged app.

Neuraflux is an experimental, independent local execution engine for GGUF language models. It allocates frozen quantized weights across GPU memory, system RAM and file-backed storage, and gives developers a direct CLI and authenticated local HTTP interface. No cloud API, no bundled model weights, no mandatory llama.cpp runtime.

**Contributors:** [contribution and benchmark guide](CONTRIBUTING.md).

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

On the same laptop, Native Studio 0.9.5 also completed a short real two-token TinyLlama Q4 test through the desktop GUI on the GPU: 571.16 MiB tracked GPU payload and 10.88 tokens/s for the hardened request, with a pinned compatible NVRTC runtime. This is not a representative benchmark.

The companion NeuraVium research integration has separately demonstrated real LoRA optimization on 3B, 7B, 13B and 34B models, including full backward traversals. These are bounded technical pilots, not an assertion of training quality on every workload or general superiority over llama.cpp. This first public preview is the inference runtime; the experimental training integration is not bundled yet.

### Qualified Windows Q8 residual acceleration (0.9.8 candidate)

On the pinned Mistral 7B Q8 GGUF artifact and RTX 2050, a CPU/RAM/GPU route corrects the residual introduced by quantizing activations. In four matched Local Studio chats (one diagnostic replay and three fresh holdouts), 48/48 generated token IDs matched the GPU-streaming reference. Decode throughput was 1.85x and whole-generation throughput 1.62x. Logits were not bitwise identical; this is a bounded result, not a guarantee of matching tokens on every prompt, hardware, or model, and not a comparison with llama.cpp. The known raw CPU Q8 route failed an earlier matched-token gate and is not selected. The optional pinned CPU payload is included only by the explicitly qualified Windows installer build and may use a different numerical route from the reference. The normal route remains available when the exact model, hardware, libraries, or reserves do not match. See [the qualification report](docs/NATIVE_CPU_Q8_RESIDUAL_20270101.md).

### Qualified optional Windows 13B dual-drive acceleration (0.9.9)

The pinned OpenLLaMA 13B Q8 base model now supports an optional verified mirror on a separate physical disk, with 512-token context and retained conversation prefixes. On the tested RTX 2050 (4 GiB), a real Native Studio second exchange reused 136 of 180 prompt tokens: first streamed token 69.44 → 18.21 s (3.81×), six-token response 81.61 → 30.42 s (2.68×), 60.7% fewer logical weight reads. All six output IDs and the full logits hash matched exactly. The steady decode rate remains approximately 0.41 token/s; this is not a general speed comparison or a native chat-template quality claim. The default route is unchanged elsewhere. See the [qualification and optional mirror setup](docs/DUAL_13B_20270102.md).

### Qualified model gallery (0.9.10)

Browse five tested GGUF artifacts with clear model capabilities, technical evidence, limits, licence and download size. Select **Qualified models** in the Studio, choose a local destination, and explicitly confirm **Download and load**. The app verifies the exact immutable Hugging Face file SHA-256, preserves free disk space and never overwrites an existing file. The installer does not bundle model weights. Existing local GGUF library remains available. [Details](docs/QUALIFIED_MODEL_GALLERY_20270102.md).

### Adaptive RAM for the verified Windows 13B dual-drive route (0.9.11)

When the pinned OpenLLaMA 13B Q8 model, separate local mirror, verified CPU library and appropriate GPU are available, Studio now automatically selects a qualified host budget of 7680, 8448 or 8960 MiB, including the 1024 MiB graph reserve. It selects a smaller profile when physical memory is insufficient and does not change model weights or relax the runtime memory limits. The existing model gallery and standard routes are unchanged. In a bounded Python 3.15.3 run the 8960 MiB route improved decode throughput 17.1% and whole-generation throughput 10.8%, with 22.4% fewer logical weight reads and all eight generated token IDs matching; maximum absolute logit difference 0.000219. The 8448 MiB route gave a smaller gain and was verified in the actual automatic Studio flow, including exact retained/cold conversation streaming. These are measurements on our 4 GiB RTX 2050, not universal speed guarantees. See [the qualification report](docs/ELASTIC_13B_20270102.md).

## Install the desktop app

- **Windows x64:** download the small `Setup.exe` and its SHA-256 from the release, then double-click to install for your user. Setup downloads pinned Python, Tk and NumPy directly from their official sources (about 51 MB once); no administrator or separate Python installation required. After setup inference is local. The installer is unsigned.
- **Linux x86_64 (Ubuntu 24.04):** the release packaging supports a `.deb` and a portable archive; availability depends on the Ubuntu build and install checks. System GUI libraries remain required. See the [installation guide](docs/INSTALLERS.md) for precise support and removal instructions.
- Model weights and optional NVIDIA runtimes are not bundled. Only download models and runtimes from sources you trust.

## Quick start from source / CLI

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

## Native Local Studio — Windows and Linux

**Choose a GGUF and start chatting.** The installed `neuraflux-gui` entry point opens a native desktop application, not a browser. The source checkout also supplies a first-run Windows double-click launcher (`launch-neuraflux.cmd`) and Linux launcher (`./launch-neuraflux.sh`, optional `--install-desktop` for a desktop menu entry). They need Python 3.15 with Tk available on the desktop, create a private `.venv-neuraflux` environment, install dependencies and open the application. No admin privileges, global PATH modification, automatic Python/model/driver download, or external inference service. On Linux, install the matching Python 3.15 Tk binding if needed.

1. Click **Choose & load GGUF**. The studio reads the model header, detects its supported architecture, calculates a local SHA-256 and chooses a conservative context, host RAM budget and hardware profile automatically. The local checksum pins that file but does not prove its origin; optionally enter a trusted publisher SHA in Advanced before loading. The existing engine verifies it independently.
2. Automatic hybrid mode uses CPU/RAM/file-backed placement and may use device-zero NVIDIA GPU memory on Windows when free VRAM is observable and an NVRTC SDK already exists. The engine's physical reserves and admission checks remain authoritative. Linux defaults to CPU; CUDA execution is Windows-only in this release. A trusted existing non-SDK runtime can be configured locally by the installer/operator using `NEURAFLUX_NVRTC` (absolute DLL path), `NEURAFLUX_NVRTC_SHA256`, and `NEURAFLUX_NVRTC_BUILTINS_SHA256`; both files must match these pins. The desktop rechecks both binaries in the child immediately before loading CUDA and holds read-only locks on Windows. This is optional and does not change global PATH. Advanced hardware controls are hidden by default. Inadequate memory, unavailable drivers or unsupported architectures produce a refusal instead of guessing.
3. Type a message and press **Generate** or Ctrl+Enter. The native interface shows actual output count, request throughput, elapsed seconds, physically available host RAM and tracked GPU peak payload when available. The development candidate streams verified token snapshots in the native interface, showing text progressively and saving only completed replies. The indicator shows prompt preparation before the first token. The public HTTP API remains non-streaming. Experimental opt-in `--verified-stream-lookup` for hybrid batch-prefill can verify short continuations copied from the current token history, reducing weight traversals when proposals match. The first token is displayed immediately; only verified tokens are emitted. EOS, logical KV rollback, and same-session prefix cache are supported. It is not enabled by default; adapters and fused Q8 batch are excluded until separately qualified. Chat options and token limit remain optional and collapsed.
4. Conversation mode includes earlier successful turns from the same verified model. A detected and verified Yi chat template uses structured messages automatically; elsewhere it is explicit generic plain-text role dialogue, not model-specific template emulation. Plain text continuation and integer token IDs are also available. Desktop turns are saved to a private local SQLite journal by default. **History** reopens earlier conversations; uncheck **Save locally** for future private turns, or use **Save transcript** for an explicit JSON export. Existing history is not deleted by unchecking. No API credentials are included in exported history. Saved files are atomically replaced with private owner-only permissions (POSIX mode 0600 / protected Windows owner-only DACL). Older Yi context pairs may be omitted with an explicit notice when its bounded context window is full; the full transcript is retained. Generated control delimiters are neutralized before reuse.
5. The same engine exposes authenticated local endpoints while the model is loaded. Copy its actual loopback endpoint and token from the API panel. Stop the model when finished. The browser interface remains optional; choose it explicitly if desired.

### Local assistant (read-only preview)

Open **Local assistant (preview)** in the left sidebar, choose one specific local project folder, and search filenames. Select up to three exact text files, optionally preview one, enter a question and explicitly confirm the analysis. Only those selected files are sent to the already loaded authenticated loopback model. The answer shows its sources and stays in this temporary dialog, outside chat history, SQLite, Redis and the conversational prefix cache. No cloud API, arbitrary shell, background monitoring, file writes or automatic actions. The loaded tokenizer/context limits still apply; large input is refused. Avoid sensitive or concurrently modified directories. This is a bounded assistant preview, not full desktop automation. See [local assistant laboratory](docs/LOCAL_AGENT_LAB.md) for precise limits.

### Model library and warm conversations (local development candidate)

See [model library and exact context reuse](docs/STUDIO_MODEL_LIBRARY.md) for header-only fit estimates, native workflow, measured 3B/7B follow-up latency, and experimental limitations. These changes are not in the public 0.9.7 installer.

### Progressive latency testing (local development candidate)

Same real questions, greedy settings and exact generated tokens/logit hashes on a mobile RTX 2050 with 4 GiB VRAM. These are experimental paired measurements, not general competitor benchmarks. For the continuous local service, widening prefill from four to eight causal positions reduced the measured first-token time:

| Model | 4 positions | 8 positions |
| --- | ---: | ---: |
| TinyLlama 1.1B Q4 | 1.52 s | 1.44 s |
| OpenLLaMA 3B Q4 | 4.27 s | 3.96 s |
| Mistral 7B Q8 | 14.12 s | 10.21 s |

Actual TinyLlama native Studio displayed the first verified token in 1.06 s in the eight-position arm and completed an eight-token answer in 1.57 s; the four-position arm had the same logits and similar UI latency. The 7B remains too slow for fluent chat. Real OpenLLaMA 13B Q8 Native Studio (base continuation, one paired run, eight verified tokens) measured first visible token 46.87 to 26.24 s with eight prefill positions and unchanged decode (~0.138 tokens/s). At 6144 instead of 3072 MiB host payload, first token was 20.27 s, post-prefill decode 0.197 tokens/s (+43.6% vs 3072 MiB with eight positions), and complete UI latency 55.83 vs 97.55 s for the original four-position reference. All three have identical full logits and token IDs; minimum free physical RAM remained 6717 MiB even in the larger RAM arm. This is a fixed-machine measurement, not fluent chat or universal improvement. The ordinary automatic profile still uses observed memory and preserves its reserves. The real Yi-1.5-34B Q4 continuous API eight-row experiment (two concurrent chat requests plus a plain-text request, one generated token each) preserved exact output IDs and full logits versus four rows. Aggregate wall time reduced 127.91 to 78.05 s (−39.0%), physical SSD reads 193.08 to 112.87 GB (−41.5%), steps 12 to 7, peak GPU temperature 71.12 C below the original 75 C ceiling. The plain-text response was EOS/empty in both arms. These are bounded first-token/concurrency results, not decode throughput or instruction-quality evidence. The development Studio automatic profile now chooses eight only on GPU Q4/Q8 paths with at least 3072 MiB host and 1792 MiB GPU payload and static placement that fits without displacing GPU weights or increasing disk-resident weights; otherwise it retains four. CPU, adapters, manual settings and the public CLI default remain four. The engine independently verifies model identity and physical reserves. Actual model headers selected eight for the tested Mistral 7B and OpenLLaMA 13B, but retained four for Yi 34B because of placement tradeoffs. A real separate 34B eight-row RAM6144 experiment retained exact outputs and reduced SSD reads from 112.87 to 90.32 GB, but elapsed only 78.05 to 75.82 s, below the sealed 15% latency gate; no speed promotion. Separately, Mistral 7B Q8 exact progressive lookup measured aggregate decode 0.565 to 0.760 tokens/s (+34.6%) on two prompts; the repeated prompt verified four extra tokens (12.38 to 6.05 s decode), while the ordinary prompt gained essentially nothing. Both output IDs and full logits hashes matched; lookup remains experimental opt-in. With 6144 rather than 3072 MiB host payload, the same ordinary Mistral prompt decoded at 0.901 instead of 0.564 tokens/s (+59.6%) and physical SSD reads fell from 25.99 GB to 0.50 GB (−98.1%), while host-to-device bytes were unchanged. Across both prompts, ordinary greedy decode 0.905 tokens/s and verified lookup 1.161 tokens/s, with identical IDs and full logits to the smaller RAM arm. Minimum free RAM was 6505 MiB. At 2048 rather than 1792 MiB GPU payload and the same 6144 MiB host budget, ordinary 7B decode time fell 7.77 to 6.89 s (seven tokens, +12.9% throughput); SSD reads reached zero, host-to-device traffic fell 46.58 to 44.44 GB (−4.6%), all IDs and full logits remained exact. Across two prompts the baseline reached 1.006 tokens/s, lookup 1.299 tokens/s, minimum free VRAM 1788 MiB and RAM 6639 MiB. This isolates the next bottleneck: transfers to the GPU, not SSD reads. Experimental CPU-only Q4 block dot (`--cpu-q4-block`) measured 0.135 to 0.277 post-prefill tokens/s on real TinyLlama Q4, two short prompts, one CPU thread, eight matching generated IDs, mean KL 9.91e-13. Floating-point reduction is reordered, so logits are not bit-identical; this is not a GPU comparison or general quality claim. The mode remains opt-in, incompatible with adapter/lookup or GPU paths; the ordinary path is unchanged. The private desktop transport uses nonce-bound HMAC and per-frame sequence verification, and does not expose a public streaming endpoint.

### Fine-tuned models (development candidate)

Select **Fine-tuned model** before starting a chat. Choose the original GGUF and the exported Neuraflux adapter `manifest.json`. The loader checks the manifest's base SHA-256, computes its local checksum, budgets adapter memory automatically, and independently verifies tensor shapes and hashes in the engine. No full model merge, extra GGUF copy, or manual GPU setting is required. Adapter identity is verified in the authenticated model status and generation response; saved history uses a distinct combined model/adapter identity so base and adapted conversations cannot share context unintentionally.

The current candidate uses ordinary hybrid adapter inference (not the continuous multi-request or pinned-I/O path). The exact base/adapter artifact pairing matters; arbitrary PEFT checkpoints or different GGUF quantizations are not accepted as exports. A successful response proves integration, not the quality of the fine-tuning.

### Updates from Local Studio

Click **Updates** to check the project's public GitHub release channel (including prereleases, because these builds are experimental). A newer version must have the expected platform-specific installer with a GitHub SHA-256 digest and matching published sidecar. Click **Download update** to fetch and verify it; the installer is never executed automatically. Click **Install update** after stopping the current model, then approve the system installer. Only Windows x64 and Ubuntu 24.04 amd64 installer assets are accepted. Windows Setup is unsigned; do not disable OS protection. Installation is per-version and does not overwrite your models or SQLite history. The candidate also offers **Check releases at startup (GitHub)**, off by default. Enabling it saves a local preference and checks only public release metadata asynchronously, without sending prompts, models, history, tokens or machine identifiers. It shows the available version on the Updates button; it never downloads or starts an installer without a separate user action. Disable the checkbox to stop future automatic checks. Otherwise no update network request is made unless you select Updates. No automatic downgrade or silent install. This is a verified download mechanism, not code signing.

### Large models and exact prefix reuse

The 0.9.7 candidate introduces an opt-in single-session in-memory KV prefix cache (distinct from SQLite/Redis exchange history). Native Studio enables it automatically in hybrid conversation mode, with a fresh random session ID for each conversation view. It only reuses complete causal prefill blocks (four by default, experimental eight-position support in the candidate) from the immediately preceding matching session and the same immutable engine. It does not reuse decode-only positions, share KV across sessions, add KV copies, persist KV or change generated token semantics. For service use enable `--batch-prefill --prefix-cache` on the hybrid engine and include `cache_session` (32 lowercase hex characters) in `/v1/chat/completions` or `/v1/generate-text`. Requests without it invalidate reuse. Treat session IDs as a local single-owner optimization, not multi-tenant isolation or authentication. Responses include `prefix_cache_tokens` and `prefill_calls`. Large Windows desktop models automatically enable guarded GPU streaming and direct/prefetched SSD reads when weights exceed combined budgets. Larger file-backed models start with conservative context/outputs and can be adjusted voluntarily.

A sealed experimental 34B Q4 prefix benchmark on RTX2050 (4 GiB) with the 0.9.6 engine and identical quantized prompt math measured a second 11-input/2-output request at 52.32 s cold vs 24.69 s with 8 cached input tokens (2.12x, exact output IDs and full logits). Physical SSD reads halved from 61.85 GB to 30.92 GB. This is a warm shared-prefix result, not a cold-start or decode acceleration claim; producing unrelated tokens still rereads weights. A separate actual 0.9.6 Chat API 28-input/4-output 34B request completed at 0.084 tokens/s after prefill (model 19.47 GB); no general speed/quality superiority is claimed.

### Durable history and Redis cache

Native Studio uses a small owner-private SQLite file (Windows `%LOCALAPPDATA%/Neuraflux/conversation.sqlite3`, Linux `~/.local/share/Neuraflux/conversation.sqlite3`). SQLite is the durable source of truth; an atomic flushed replacement is used instead of plaintext WAL sidecars. It is not encryption at rest. Saved exchanges remain available across ordinary process restarts (not a guarantee against storage failure or power loss); **History** opens and can delete up to 100 recent local conversations (Redis copies expire separately). Turn persistence is bounded to 16 MiB per database; on write failure the interface explicitly reports that the turn was not saved and offers JSON export. Choose a separate history path with `NEURAFLUX_DESKTOP_HISTORY_DB`, or disable local autosave via `NEURAFLUX_NO_HISTORY=1`.

For developers serving the API, explicitly set `NEURAFLUX_API_HISTORY_DB` to a separate private SQLite file. Successful authenticated generation requests and responses are recorded without transport headers or tokens; the authenticated `GET /v1/history` returns the five most recent exchanges (bounded further by response size), with `history_recorded` in generation responses when enabled. The API remains single-owner and loopback-only; this is not multi-tenant storage.

Optional Redis Streams cache: the desktop installers include the pinned Redis client; for source installs use `pip install 'neuraflux[redis]'` in the same interpreter. Start a trusted **local** Redis instance, then configure a dedicated ACL user restricted to `neuraflux:exchanges:*` and necessary stream commands; disable unauthenticated access. Set `NEURAFLUX_REDIS_URL=redis://USERNAME:PASSWORD@127.0.0.1:6379/0` in the private environment (URL-encode credentials, do not commit them). Unauthenticated Redis is refused. Do not expose Redis publicly. No Redis server is installed by the desktop installers. Redis receives explicitly enabled exchange content in a namespaced stream with at most 512 events and seven days of inactivity TTL. The SQLite journal retains pending events when Redis is unavailable; the next saved exchange retries up to 32 in the background. API responses report queued projection without waiting for the cache. Replays use stable event IDs. Redis history reads are checked against SQLite and fall back on any cache miss or mismatch. Redis is not durable storage, not a model response cache or a GPU KV cache. No generation settings or output semantics are changed. Avoid storing secrets in prompts, and treat both history stores as private. Disabling storage does not erase existing data. Stop Neuraflux before removing a history file; Redis copies expire independently. Back up or export before removal.

### Local API

With the bearer token and `http://127.0.0.1:PORT` displayed by the desktop application:

```bash
curl -H "Authorization: Bearer YOUR_TOKEN" http://127.0.0.1:PORT/v1/models
curl -H "Authorization: Bearer YOUR_TOKEN" -H "Content-Type: application/json" -d '{"text":"Hello","max_new_tokens":16}' http://127.0.0.1:PORT/v1/generate-text
```

`POST /v1/generate` accepts `{"tokens":[1,2],"max_new_tokens":16}` and `GET /health` checks readiness. The token must be local and never shared externally. Browser origins are rejected by the direct API. The server serializes requests on a single engine and binds exclusively to loopback. The desktop starts the child on an OS-assigned port, verifies readiness from its private process pipe, and uses one-time HMAC proofs for native requests and responses instead of transmitting the bearer. Public local API callers still use the copied bearer. On desktop shutdown, closing the private child input pipe stops generation at an engine guard boundary.

For **the exact verified Yi-1.5-34B-Chat template and matching tokenizer contract** only, `GET /v1/models` reports `chat_template: "yi-chatml-v1"` and the model ID (SHA-256). `POST /v1/chat/completions` accepts alternating user/assistant text messages, an optional leading system message, `max_tokens`, and non-streaming greedy generation (`stream:false`, temperature 0, top_p 1, n 1). The response contains OpenAI-style `choices`, `usage` and a `neuraflux` metrics extension. Unsupported models/fields or streaming are refused; this is a narrow, tested API subset, not universal OpenAI compatibility. No arbitrary GGUF Jinja chat template is executed.

```bash
curl -H "Authorization: Bearer YOUR_TOKEN" -H "Content-Type: application/json" -d '{"model":"MODEL_ID_FROM_MODELS","messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"stream":false}' http://127.0.0.1:PORT/v1/chat/completions
```

### Optional browser UI and headless use

The web GUI can still be enabled directly with the existing CLI (including `neuraflux.pyz`):

```bash
neuraflux serve --gui --model model.gguf --sha256 MODEL_SHA256 --ram-mib 2048 --port 8765
```

Open `http://127.0.0.1:8765/gui/` and use the same local bearer token. This optional interface is same-origin only, does not expose a file browser API, does not store prompts or tokens, and does not request external services. The original CLI and HTTP routes are preserved. A native desktop application and web GUI are included in the deterministic zip application; native launch is `python neuraflux.pyz gui-launch`. No Python runtime, model, or NVIDIA redistributable is bundled in the source/zipapp distribution.

## Continuous local HTTP API (experimental, explicitly opt-in)

`serve-batch` is a separate, local-only service; the existing `serve`,
native chat and plain-text APIs remain unchanged. Continuous scheduling
admits new requests while other generations are running, shares weight
passes across independent slots, and allocates private KV for each slot.
There is no cross-session prefix sharing, persistence, browser/CORS access
or automatic migration to this mode.

```bash
# Set NEURAFLUX_API_TOKEN in your terminal environment to a random,
# URL-safe 32–128 character secret, then:
neuraflux serve-batch --model model.gguf --sha256 MODEL_SHA256 --context 128 \
  --ram-mib 3072 --parallel-slots 2 --pending-limit 8 --batch-window-ms 5 --port 8766
```

Send independent concurrent HTTP requests to the local listener, with
`Authorization: Bearer <NEURAFLUX_API_TOKEN>` and JSON content type.
Available POST routes:

- `/v1/batch/generate`: `{"tokens":[1,2,3],"max_new_tokens":4}` (integer token IDs).
- `/v1/generate-text`: `{"text":"Hello","max_new_tokens":4}` for a supported
  Llama/SentencePiece tokenizer. Returns decoded text, tokens, digest and stop reason.
- `/v1/chat/completions`: only if the GGUF's exact recognized Yi ChatML
  template and tokenizer contract are valid, for example
  `{"model":"MODEL_SHA256","messages":[{"role":"user","content":"Hello"}],"max_tokens":4,"stream":false,"temperature":0}`.
  Returns a non-streaming OpenAI-compatible completion with usage, finish reason
  and Neuraflux per-request digests/timing. Roles and context limits are checked.

Tokenization, recognized template rendering, inference and decoding
all run on the same owner thread; one invalid/expired request cannot mutate
another slot. Only greedy decoding is supported (`temperature=0`, `top_p=1`,
`n=1`); no stream, arbitrary templates or `cache_session`. Text input is
bounded to 8192 UTF-8 bytes and the configured model context. No implicit
conversation storage, prefix sharing or Redis history is enabled.

Authenticated `GET /v1/models` advertises the exact model SHA,
`text_enabled` and recognized `chat_template` when available.
`GET /health` includes available routes, tokenizer reservation, global
batch steps, scheduled rows, multi-slot steps and cumulative engine read
counters; those counters are not attributed to individual clients. Tokenizer,
text output and HTTP mailbox reservations are included in the declared host
RAM cap. An unsupported tokenizer or insufficient tokenizer budget leaves
token-ID generation available; the optional text/chat routes refuse requests.
Responses include generation/first-token durations including queue time.

Limits: 2–4 simultaneous independent KV slots, 2–32 total outstanding
requests (must be at least the slot count), 0–50 ms idle coalescing
window, 128 generated token maximum, and a bounded HTTP listener. 429 is
admission saturation; 408 is a deadline including queue and tokenizer
work. A timeout does not interrupt a running tokenizer/kernel; the owner
discards its output and clears its slot at a safe boundary. Disconnection
does not imply immediate cancellation. A shared engine fault fails all
pending requests, requiring restart. No model downloads, automatic
background execution or external serving are offered.

Windows GPU mode is experimental: fused Q8_0, or explicit --pinned-io for the general-quant direct path. It requires
explicit direct/prefetch/streaming, a positive GPU budget and verified
NVRTC + builtins SHA-256 pins. Example (replace every placeholder with
verified local values):

```powershell
neuraflux serve-batch --model MODEL.gguf --sha256 MODEL_SHA256 --context 64 `
  --ram-mib 3072 --gpu-mib 2304 --direct --prefetch --stream-gpu `
  --nvrtc NVRTC.dll --nvrtc-sha256 NVRTC_SHA256 --nvrtc-builtins-sha256 BUILTINS_SHA256 `
  --parallel-slots 2 --pending-limit 3 --deadline-s 120 --port 8766
```

CPU synthetic tests exercise a real CLI listener and zipapp with token,
plain-text and recognized Yi chat HTTP requests, including concurrent
mixed routes with exact greedy tokens, logits digests, decoded responses
and usage compared with serial generation. Tests cover queue overload,
deadline isolation during tokenizer or kernel work, slot reuse and
auth/host restrictions. Real-model GPU text/chat HTTP parity and throughput require separate validation.

**Measured on a 4 GiB RTX 2050:** 7B Q8_0 real authenticated HTTP throughput +80.5% (17.27 to 9.57 s for three staggered requests), with identical logits and 44.4% fewer physical SSD reads. Research-engine results: +77.2% on 13B Q8_0 and +45.6% on 34B Q4_0. These are matched serial comparisons of Neuraflux, not competitor speed claims or universal guarantees. [Methodology and scope](docs/CONTINUOUS_BATCH_BENCHMARK.md).

## Supported scope and limitations

Dense Llama-style RoPE/RMSNorm/SwiGLU architecture, including validated MHA and GQA configurations. GGUF Q4_0, Q8_0 and supported Q6_K/FP16 paths, subject to strict tensor, tokenizer and backend checks. Not all model families, quantization variants, chat templates or architectures are supported. Numerical parity and throughput are separate criteria. Long contexts and concurrent public serving need further qualification.

## Development

```bash
pip install numpy
PYTHONPATH=backend python -m unittest inference_engine.test_standalone inference_engine.test_spm_tokenizer_contract inference_engine.test_gui inference_engine.test_chat_contract inference_engine.test_desktop_hardening
python scripts/build_neuraflux_standalone.py neuraflux.pyz
```

Use the equivalent environment assignment on PowerShell. Tests use invented tiny GGUFs and do not download training data or model weights. For an existing authorised real model, `PYTHONPATH=backend python scripts/validate_native_real.py MODEL.gguf SHA256` runs a bounded native UI acceptance with at most two output tokens (add `--cpu-only` to explicitly limit it to CPU). On a machine with Chromium, run `node scripts/test_gui_browser.mjs /path/to/python /path/to/chromium` from the repository root for the optional real-browser acceptance (Node 24+, no extra JavaScript dependency). Release builds are immutable and fingerprinted in SOURCE_MANIFEST.json.

## NeuraVium and Neuraflux

Neuraflux is the execution runtime. NeuraVium is the separate adaptive orchestration and training research system. Applications can use Neuraflux independently. We intend to publish reproducible benchmarks and versioned improvements without coupling the public runtime to the private orchestration layer.

## License

Apache License 2.0. Model weights and third-party runtimes remain subject to their own licenses. The source repository contains no model weights or third-party runtimes. The Windows setup downloads third-party runtimes directly from upstream; the Linux packages include CPython and NumPy with license notices. NVIDIA runtimes and model weights are not bundled.

**Local Studio conversations:** the light-first Studio keeps saved chats and projects in a left sidebar, with optional dark mode. The centre shows an explicit Choose model action before any message can be sent, and a live elapsed-time three-dot indicator while inspecting, loading, generating or analysing files. Model/API controls and detailed performance cards are tucked behind Model / API. Create, rename, move or select a conversation without changing the model; a new conversation starts a new context. SQLite keeps metadata and transcripts locally; Redis remains an optional exchange cache, not the source of truth.

**Pinned direct I/O (experimental):** explicit Windows hybrid GPU option `--pinned-io` with `--direct --prefetch --stream-gpu`, without adapters or fused Q8 batch. Two aligned buffers fit within the declared RAM plan; pinning is capped at 1 GiB and fails closed. Local Studio may try this path for Windows models at least 16 GiB with pinned NVIDIA libraries and automatic SSD placement. If registration cannot safely complete, it uses copied buffers with honest telemetry.

**Optional compact-tree profiles:** exact-model OpenLLaMA 13B Q8 and Yi 34B Q4 on the qualified RTX 2050 dual-NVMe configuration. On two fresh 13B context-512 prompts the compact tree improved decode 2.11× versus the linear drafter, and the packaged Studio replay streamed 32/32 exact tokens. These are bounded, model-specific research results, not conversational quality or universal speed claims. [Profile setup, measured performance and limits](docs/COMPACT_TREE_PROFILES_20270102.md).

**Fine-tuned local adapters (0.9.13):** optional bounded LoRA value-projection overlays on the same two exact base models, with immutable base weights and verified full logits. Short matched adapted-target tests achieved 2.33x and 2.45x decode versus their respective greedy paths; not a claim of general model quality or throughput. See the compact profile guide for limits.
