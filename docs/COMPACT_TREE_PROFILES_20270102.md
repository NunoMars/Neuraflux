# Compact tree verification — optional local profiles

Neuraflux verifies every emitted token against its target model. A separate, CPU-only, SHA-pinned llama.cpp server proposes a bounded probability tree; it never emits unverified target tokens. Sharing prefix KV and checking up to seven candidate nodes in one pass amortizes slow reads and transfers. Target weights, model quantization and greedy reductions are unchanged. This is not a guarantee of higher task quality, general GGUF support, or faster performance than another runtime.

## Measured result on a constrained laptop

Intel i5-11400H, 24 GB asymmetric DDR4, RTX 2050 4 GiB, two physical NVMe drives. All comparisons use the same target artifact and greedy full-logit digest. Large contexts and unrelated models are not automatically qualified.

| Target | Context | Matched comparison | Result |
| --- | ---: | --- | --- |
| OpenLLaMA 13B Q8_0 | 128 | Two new 16-token continuations: linear draft vs compact tree | 32/32 exact token IDs and logit hashes; 1.216 → 1.821 tokens/s (+49.8%) |
| OpenLLaMA 13B Q8_0 | 512 | Two new 69–70 token prompts, 16 outputs each | 32/32 exact IDs and logit hashes; 0.367 → 0.775 tokens/s (2.11×). Prefill about 29 s per prompt. |
| OpenLLaMA 13B Q8_0 | 512 | Packaged native Studio replay of the same two prompts | 32/32 verified streamed frames; 0.738 tokens/s, 2.01× indicative cross-run decode. Explicit local profile; automatic budget was insufficient. |
| OpenLLaMA 13B Q8_0 | 512 | Packaged 0.9.12 automatic profile: 8704 MiB host | 32/32 exact streamed IDs; 0.785 tokens/s, 2.14x indicative decode. Same-session continuation retained 40 positions; prefill 22.74 to 6.67 s (3.41x), exact six output tokens and logits. |
| Yi-1.5-34B-Chat Q4_0 | 256 | Three short matched code/French/Portuguese replays, compact tree vs retained linear draft | 44 exact IDs and logits; aggregate 0.448 → 0.629 tokens/s (+40.3%). Packaged native Studio replay 44 exact events, 0.581 tokens/s. |

The OpenLLaMA artifact is a base completion model, not an instruction-tuned coding assistant. The measured outputs sometimes continue or repeat the question. These results validate execution fidelity, not usefulness for coding. Time to first token and sustained decode are distinct; a usable conversational rate is not established by these short results. No comparative victory over llama.cpp or Magnitude has been measured under the same test conditions.

## Local optional setup (Windows, exact hardware and model artifacts only)

Default Studio remains available without these profiles. The following advanced configuration is opt-in. The ordinary automatic profile is retained when the extra memory cap or physical hardware checks fail. No models, mirror weights, secret strings, or private paths are bundled with the app.

### OpenLLaMA 13B

- Target: `maddes8cht/openlm-research-open_llama_13b-gguf`, revision `d0b18a9e861929332a7d43ecd2f5efdd1f15059b`, `openlm-research-open_llama_13b-Q8_0.gguf`, SHA-256 `fad86df69188f5748f42d4e1b7f32f6bfb7291caf84803cf3e7c33b94bd3e1f3`.
- Drafter: `SlyEcho/open_llama_3b_gguf`, revision `0efc97a630ab3abcebc8c16d8a844e1996b42cc5`, `open-llama-3b-q4_0.gguf`, SHA-256 `9a496b3352a7153be348279eb9205901524b71659e1b8700217d61b24af16b68`. Exact token ID mapping is independently checked.
- Use `neuraflux prepare-dual-13b --model MODEL.gguf --destination NEW-MIRROR-DIR` as documented in [the dual 13B guide](DUAL_13B_20270102.md). Source and mirror must be on different physical disks. The target model and draft remain separate.
- The pinned upstream [llama.cpp b13368 runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) must contain the exact DLL/executable set and hashes in `yi34b_draft_runtime_pins.json` (Windows CUDA portable archive plus its matching runtime dependencies). No runtime download is made by this profile. Use the existing verified runtime, not an arbitrary alternative version.

Create a small JSON file with exactly `pack`, `draft_model` and `runtime_dir` (each a local path). Set `NEURAFLUX_COMPACT13_PROFILE` to its path in the environment of the Studio launcher. The candidate uses 8704 MiB combined host budget (5760 target, 512 CPU graph reserve, 2432 drafter), 2560 MiB GPU and 512 token context. The 88-matrix graph limit is enforced before allocation: 396 MiB native contexts plus 4 MiB workspace, with 112 MiB additional headroom. It requires the unchanged minimum 13440 MiB physically available, plus the ordinary Studio automatic-cap margin. A direct explicit local serve request must pass the same physical checks. The user must have at least 3960 MiB available VRAM before init; minimum operating reserves remain 4096 MiB physical host, 512 MiB VRAM, and temperature below 75°C.

### Yi 34B compact tree

- Target: `second-state/Yi-1.5-34B-Chat-GGUF`, revision `428647f8074bc293667a8e7a019b425939535853`, `Yi-1.5-34B-Chat-Q4_0.gguf`, SHA-256 `604ed72026eb835e2c7d5ceb22fb5c0c7a2f14b33a5e3235717507847265a4dd`.
- Drafter: `Yi-1.5-6B-Chat-Q2_K.gguf`, SHA-256 `e0671cd5607f38d8e6354a2d194e88ca98886a77c617b532367162d6efb25c8e`. Exact tokenizer fields checked. Same pinned llama.cpp runtime as above.
- Prepare the verified 5,276,565,504-byte source-derived mirror on a distinct physical drive via `neuraflux prepare-dual-34b --model MODEL.gguf --destination NEW-MIRROR-DIR`. All extents and their hashes must match the bundled metadata. The 15 GiB free-space floor after copying remains mandatory; no source mutation.
- The native CPU helper is built from `backend/inference_engine/q4_exact_cpu.c`: `zig cc -shared -O3 -mavx2 -mf16c -ffp-contract=off -fno-fast-math backend/inference_engine/q4_exact_cpu.c -o neuraflux_q4_exact.dll`. The tested compiler was Zig 0.17.1 Windows x86_64. The runtime accepts only DLL SHA-256 `1104a0810fb2ee25f09d72840e2fed0170dceee7e30f83669355b790fb9fc1d1`. A mismatched rebuild is not accepted. The experimental helper is not bundled by default.

Create a JSON file with exactly `pack`, `cpu_dll`, `draft_model`, `runtime_dir` and `policy` (`compact7`). Set `NEURAFLUX_YI34B_PROFILE` to its path before starting Studio. The compact profile admits 7168 MiB host budget, 2528 MiB GPU, 256 context, with physical minimum 12068 MiB before initialization, 3960 MiB VRAM and the same hard operating reserves. The CPU draft is launched privately on loopback with an ephemeral credential and belongs to a kill-on-close Windows job. It is not a public API, and cannot replace the target engine.

The optional pinning candidate (`policy: compact7_pinned`) registers existing RAM weight buffers without copying them into another allocation. This is useful only for weights actually staged to the GPU, not CPU-owned single-position matrices or fully GPU-resident models. The cap is 1536 MiB, and the 5 GiB physical free-RAM check is applied before registrations. On two fresh 12-token integrated 34B comparisons it streamed 24/24 exact tokens, but aggregate decode changed only 0.613 → 0.621 tokens/s (+1.27%; one request +2.6%, one −1.4%). This failed the prospective 5% promotion criterion. Retained as an experimental opt-in only, not a default or a guaranteed speedup. Earlier single-trace +9.6% did not generalize to this pair.

## Optional compact profiles with LoRA adapters (0.9.13)

Select the exact local base model and adapter manifest using Studio's existing adapter picker. Only schema 1 `direct_gguf_rows` LoRA value projections are admitted by the compact route: `b0.v` through `b39.v` (13B, 5120 x 5120) or `b0.v` through `b59.v` (34B, 1024 x 7168), rank 1-4, finite alpha magnitude at most 32, exact base SHA and verified tensor geometry, size, hash and finite FP32 contents. Magnitude adapters and other projections use the existing conservative path; the pinned-RAM experimental Yi profile does not admit adapters. Manifests use the existing adapter export format. No training data, adapter weights or model weights are bundled. These are optional profiles, not new hardware support.

The adapter receives a separate 64 MiB allowance: 8768 MiB total host for 13B and 7232 MiB for Yi34B, without reducing the 512 MiB 13B native graph allotment or any existing physical reserves. The 13B physical floor remains 13440 MiB; Yi34B requires 12132 MiB. GPU caps and contexts remain unchanged. Actual payloads in the two tests were 327680 and 262144 bytes. Every token remains target-verified.

| Frozen adapter target | Greedy decode | Compact decode | Verified output |
| --- | ---: | ---: | --- |
| OpenLLaMA 13B Q8, 512 context | 0.373 t/s | 0.870 t/s (2.33x) | 24/24 IDs and full-logit hashes exact; 2.25x versus matched linear speculation |
| Yi 34B Q4, 256 context | 0.221 t/s | 0.541 t/s (2.45x) | 24/24 IDs and full-logit hashes exact |

Same packaged native Studio candidate: 13B 0.843 t/s, Yi34B 0.534 t/s, each 24/24 exact streamed tokens and logit hashes. Cross-run speeds are indicative. On the adapted 13B, a repeated conversation retained 40 positions, reducing prefill from 22.30 s to 6.61 s (3.37x); six continuations and their logits matched exactly with a cold cache. These are comparisons against the same adapted target, not unadapted weights or competing inference engines. Absolute speeds remain low; no claim of instruction quality or training acceleration. Other adapter shapes and systems require independent qualification.
