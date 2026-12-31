# Continuous batching: measured beyond VRAM

These are bounded technical measurements on one Windows laptop with an RTX 2050 mobile (4 GiB VRAM), Intel Core i5-11400H, 24 GB asymmetric DDR4 and NVMe storage. Each arm uses the same model, quantization, engine configuration, prompt IDs and requested output counts. Two independent KV slots, fixed GPU payload cap 2304 MiB and RAM payload cap 3072 MiB. Serial A / staggered continuous B / serial A2; reported throughput ratio is mean serial wall time divided by B wall time minus one. No model download or external server. Results are not a benchmark against another runtime and do not establish long-context, sampling or model-quality equivalence.

| Model | Execution path | Serial mean | Continuous | Aggregate throughput gain | Physical SSD reads reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| Mistral 7B Q8_0 | Research engine | 16.18 s | 8.93 s | +81.2% | 44.4% |
| OpenLLaMA 13B Q8_0 | Research engine | 44.47 s | 25.10 s | +77.2% | 44.4% |
| Yi 1.5 34B Q4_0 | Research engine, pinned direct buffers | 47.45 s | 32.59 s | +45.6% | 33.3% |
| Mistral 7B Q8_0 | Actual authenticated local HTTP service | 17.27 s | 9.57 s | +80.5% | 44.4% |
| Yi 1.5 34B Q4_0 | Actual authenticated local HTTP service, pinned direct buffers | 50.39 s | 40.26 s | +25.2% | 16.7% |

In each case all generated token IDs and full float32 logit SHA-256 digests are identical between serial and continuous arms. The 7B and 13B tests generated nine total tokens across three staggered requests; the 34B test generated six. The HTTP run saw two active KV slots and four shared-slot steps; the third queued request waited longer for its first token. This improves the aggregate workload, not necessarily every individual request latency. The service remains opt-in, local-only and greedy. The 34B token-ID HTTP run also passes exact parity; its arrival timing produced fewer shared steps than the research fixture, so the real service gain is lower. These token-ID results do not qualify real-model chat or every arrival pattern.

One separate 34B single-request transport test used pinned direct read slots: serial pageable controls 38.37 and 37.58 s versus 26.14 s pinned (+45.3% aggregate throughput), identical outputs and bytes transferred. A candidate CLI integration run reproduced the identical logit digest in 26.46 s. This is separate from the batching experiment and gains must not be multiplied.

Source inspiration: [tract-llm](https://github.com/lapoule-dev/tract-llm/tree/ad149f64bd21d8f51bc80ed105c08b186b059b68) (MIT), iteration-level admission and chunked scheduling, and [SGLang RadixAttention](https://arxiv.org/abs/2312.07104). Neuraflux implements its own bounded scheduling and single-session exact prefix reuse; it does not yet implement a shared cross-session radix cache. No source from tract-llm was copied.
