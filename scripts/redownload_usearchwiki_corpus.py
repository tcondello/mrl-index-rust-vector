#!/usr/bin/env python3
"""Rebuild corpus.f16 by streaming USearchWiki shards (deletes each shard after append)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

DIMS = 768
VEC = DIMS * 2


def main() -> None:
    root = Path("bench_data/usearchwiki")
    index = Path("bench_indexes/usearchwiki_e2e_v2")
    cat = json.loads((index / "shard_catalog.json").read_text())
    out = index / "corpus.f16"
    expected = int(cat["approx_n"])
    if out.exists() and out.stat().st_size // VEC == expected:
        print(f"corpus already complete: {expected} vectors", flush=True)
        return
    if out.exists():
        print("removing partial corpus", flush=True)
        out.unlink()

    written = 0
    with out.open("wb") as corpus:
        shards = cat["shards"]
        for i, sh in enumerate(shards):
            rel = sh["body_f16bin"]
            dest = root / rel
            print(f"[{i+1}/{len(shards)}] {rel}", flush=True)
            if not dest.is_file():
                subprocess.check_call(
                    [
                        "hf",
                        "download",
                        "unum-cloud/USearchWiki",
                        "--repo-type",
                        "dataset",
                        "--include",
                        rel,
                        "--local-dir",
                        str(root),
                    ]
                )
            with dest.open("rb") as f:
                n, d = struct.unpack("<II", f.read(8))
                if d != DIMS:
                    raise SystemExit(f"bad dims {d} in {rel}")
                while True:
                    buf = f.read(64 * 1024 * VEC)
                    if not buf:
                        break
                    if len(buf) % VEC:
                        raise SystemExit(f"ragged read in {rel}")
                    corpus.write(buf)
                    written += len(buf) // VEC
            dest.unlink(missing_ok=True)
            print(f"  total_vecs={written}", flush=True)
    print(f"DONE written={written} expected={expected}", flush=True)
    if written != expected:
        sys.exit(2)


if __name__ == "__main__":
    main()
