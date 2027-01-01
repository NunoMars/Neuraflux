"""Validate the exact three binary packages and their SHA256 companions."""
import argparse
import hashlib
from pathlib import Path
import re

def validate(root,version):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",version):
        raise ValueError("invalid version")
    root=Path(root)
    names=[f"Neuraflux-{version}-windows-x64-Setup.exe",f"Neuraflux-{version}-linux-x64.tar.gz",f"Neuraflux-{version}-ubuntu24.04-amd64.deb"]
    expected={name for binary in names for name in (binary,binary+".sha256")}
    if {x.name for x in root.iterdir()}!=expected:
        raise ValueError("unexpected release asset set")
    for name in names:
        binary=root/name; proof=root/(name+".sha256")
        if any(x.is_symlink() or not x.is_file() or x.stat().st_size==0 for x in (binary,proof)):
            raise ValueError("invalid release asset")
        line=proof.read_text(encoding="ascii").strip()
        match=re.fullmatch(r"([0-9a-f]{64})  "+re.escape(name),line)
        if not match:
            raise ValueError(f"invalid checksum filename: {name}")
        with binary.open("rb") as f: actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual!=match[1]:
            raise ValueError(f"checksum mismatch: {name}")
    return sorted(expected)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("version")
    args=parser.parse_args()
    print("\n".join(validate(args.directory,args.version)))
