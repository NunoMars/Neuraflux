"""Build an offline, deterministic Python zip application from the same engine.

No models, credentials, data, runtime binaries or third-party packages are bundled.
NumPy is an external runtime dependency. Do not treat this as a signed release.
"""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


MODULES = (
    "__init__.py", "runtime.py", "quant.py", "packed.py", "gguf.py",
    "gguf_direct.py", "cuda.py", "quant_cuda.py", "warp_cuda.py", "resident_cuda.py",
    "graph_cuda.py", "native_half_cuda.py", "aligned_q4_cuda.py", "token_graph_cuda.py", "bundle_graph_cuda.py", "spm_tokenizer.py", "adapter_gguf.py", "resident_adapter_cuda.py", "speculative.py", "q8_batch_cuda.py", "q8_batch_gguf.py", "native_cpu_q8.py", "native_cpu_low_memory.py", "alternating_disk_gguf.py", "general_pinned_borrowed_gguf.py", "standalone.py", "desktop_launcher.py", "native_studio.py", "auto_profile.py", "conversation.py", "chat_contract.py", "instruction_templates.py", "model_catalog.py", "model_catalog_dialog.py", "draft_vocab.py", "native_graph_draft.py", "q4_block_cpu.py", "local_auth.py", "private_history.py", "exchange_journal.py", "nvrtc_pins.py", "updater.py", "local_agent.py", "local_agent_dialog.py", "independent_batch.py", "continuous_batch.py", "continuous_api.py", "dual_nvme_gguf.py", "dual_route_13b.py", "split_upload.py", "dual_13b_index.json", "qualified_models.py", "qualified_gallery.py", "yi34b_route.py", "yi34b_draft_runtime_pins.json", "yi34b_index.json", "dual_q4_nvme.py", "elastic_async_decode.py", "elastic_host_budget.py", "elastic_stream_plan.py", "exact_reduction_cuda.py", "q4_burst8_cuda.py", "q4_burst_cuda.py", "q4_elastic_burst.py", "q4_exact_cpu.py", "q4_exact_hybrid.py", "retained_draft.py", "tree_verification.py", "probability_tree.py", "tree_stream.py", "compact13_route.py", "pinned_ram_tree.py", "compact_adapter_tree.py",
)


def build(output):
    root = Path(__file__).resolve().parents[1] / "backend" / "inference_engine"
    output = Path(output)
    files = {f"inference_engine/{name}": (root / name).read_bytes() for name in MODULES}
    files.update({f"inference_engine/gui/{name}": (root / "gui" / name).read_bytes() for name in ("index.html", "app.js", "style.css", "neuraflux-logo.png", "neuraflux-logo.svg", "neuraflux-logo.ico", "neuraflux-wordmark.svg")})
    files["__main__.py"] = b"from inference_engine.standalone import main\nraise SystemExit(main())\n"
    with output.open("xb") as raw:
        with ZipFile(raw, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for name, payload in sorted(files.items()):
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, payload)
    return hashlib.sha256(output.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="new .pyz path; never overwritten")
    args = p.parse_args()
    print(build(args.output))


if __name__ == "__main__":
    main()
