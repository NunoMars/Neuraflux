"""Verify installed optional CPU runtime using only its private interpreter.
No model download, no GPU use, no user configuration or data.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from inference_engine.auto_profile import installed_native_cpu_runtime
from inference_engine.native_cpu_q8 import CPULibrary, GGMLBorrowedMatvec, PINS, corrected_native

NOTICES={
    "LICENSE-GGML-MIT":"94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
    "LICENSE-LLVM-OpenMP":"fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4",
}
ARCHIVE_SHA="587ec596e095bfdfa796197e47a8cd7116e580bf654d853f46fa5dd6e4efe70e"


def verify_payload(folder):
    expected={**PINS,**NOTICES}
    if not folder.is_dir() or folder.is_symlink() or set(x.name for x in folder.iterdir())!=set(expected)|{"PROVENANCE.json"}:
        raise ValueError("unexpected installed native CPU payload")
    manifest=json.loads((folder/"PROVENANCE.json").read_text(encoding="utf-8"))
    if manifest.get("archive_sha256")!=ARCHIVE_SHA or manifest.get("archive_size")!=229711961:
        raise ValueError("unapproved provenance")
    for name,pin in expected.items():
        path=folder/name
        if not path.is_file() or path.is_symlink():raise ValueError("unsafe installed file")
        with path.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest!=pin or manifest["files"][name]!={"sha256":pin,"size":path.stat().st_size}:
            raise ValueError("installed native CPU integrity mismatch")
    return len(expected)


def compute_smoke(folder):
    from numpy._core._multiarray_umath import __cpu_features__
    if not all(__cpu_features__.get(x,False) for x in ("AVX2","FMA3","F16C")):
        return "unsupported runner CPU; payload verified, native execution not qualified there"
    lib=CPULibrary(folder)
    try:
        raw=np.zeros(34*128+64,np.uint8);a=raw[(-raw.ctypes.data)%32:][:34*128]
        for offset in range(0,len(a),34):
            a[offset:offset+2]=np.array([.125],np.float16).view(np.uint8)
            a[offset+2:offset+34]=np.arange(32,dtype=np.uint8)
        x=np.ones((8,1024),np.float32)
        mat=GGMLBorrowedMatvec(a,(4,1024),x,lib)
        try:
            expected=mat.compute(x)
            used=mat.b.ggml_used_mem(mat.ctx)
            if expected.shape!=(8,4) or not np.isfinite(expected).all() or expected[0,0]<100:
                raise RuntimeError("native CPU smoke output invalid")
            for _ in range(20):np.testing.assert_array_equal(mat.compute(x),expected)
            if mat.b.ggml_used_mem(mat.ctx)!=used:raise RuntimeError("native graph allocation changed")
            from inference_engine.quant import decode
            rng=np.random.default_rng(42)
            varied=rng.standard_normal((8,1024)).astype(np.float32)
            weights=decode(a.reshape(4,32,34),"q8_0").astype(np.float64)
            ref=varied.astype(np.float64)@weights.T
            naive=mat.compute(varied)
            corrected=corrected_native(mat,varied)
            if np.linalg.norm(corrected-ref)>.1*np.linalg.norm(naive-ref):
                raise RuntimeError("installed residual correction accuracy")
            np.testing.assert_array_equal(corrected,corrected_native(mat,varied))
            return "20 identical native calculations; graph allocation stable; residual accuracy smoke passed"
        finally:mat.close()
    finally:lib.close()


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve(strict=True)
    folder=root/"ggml-cpu"
    assert installed_native_cpu_runtime()==str(folder), "native runtime not discovered in its isolated installation"
    print(json.dumps({"verified_files":verify_payload(folder),"execution":compute_smoke(folder)}))
