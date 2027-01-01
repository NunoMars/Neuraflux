# Contributing to Neuraflux

Thanks for helping make local inference practical on ordinary hardware. Contributions are welcome, including Windows and Linux usability, supported-model compatibility, memory planning, reproducible benchmarks and documentation.

## Start here

1. Fork the repository and create a focused branch.
2. Use Python 3.15.3 and NumPy 2.6.0 (the versions used by CI).
3. From the repository root, run the CPU test suite. No model download, CUDA installation or cloud credentials is needed for most tests.

PowerShell:

```powershell
$env:PYTHONPATH = "backend"
$env:NEURAFLUX_NO_HISTORY = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m pip install numpy==2.6.0
python -m unittest discover -s backend/inference_engine -t backend -p "test_*.py"
```

Linux:

```bash
export PYTHONPATH=backend NEURAFLUX_NO_HISTORY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.6.0
python -m unittest discover -s backend/inference_engine -t backend -p 'test_*.py'
```

GUI checks require an available Tk display; Redis integration requires an isolated Redis test service. State which tests were skipped and why. After staging only your intended source changes, run `python scripts/source_manifest.py --write`, stage `SOURCE_MANIFEST.json`, then verify it with `python scripts/source_manifest.py`.

## Performance contributions

Open a focused issue or pull request with:

- model architecture, quantization, immutable model SHA-256, runtime revision, hardware and driver;
- identical input IDs, context, memory budgets, and output length for the reference and candidate;
- first-token latency, generation throughput, RAM/VRAM, and transfer or disk counters where applicable;
- output-token and full-logit comparison, or a separately justified numerical tolerance;
- repeated paired measurements, including negative results and environmental skips. Distinguish cold startup, prompt reading, steady decoding, warm conversation and concurrent throughput.

Never claim a speed win from different settings, a different model or a smaller output. Experimental flags remain opt-in until validated. Do not remove physical-memory or thermal admission controls to make a benchmark pass.

## Pull request review

Prefer small, reviewable changes and include tests for the entry point affected. Add documentation for behavior changes. Report the full compatibility and security impact, especially for file access, private conversation data, local API authentication, model integrity and installers.

All contributed code must have a compatible license and attribution where applicable. Do not upload model weights, secrets, private conversations, machine-specific paths, or proprietary data. Please use synthetic examples for bug reports. Report security issues privately through GitHub if private vulnerability reporting is enabled, rather than posting exploit details publicly.

The maintainers review the implementation and test evidence before merging or releasing changes. Apache-2.0 applies to this project's code; see LICENSE and NOTICE.

