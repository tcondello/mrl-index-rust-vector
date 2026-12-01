#!/usr/bin/env python3
"""Fair 61M USearchWiki external baselines (FAISS compressed + optional kANNolo).

Runs against a built `bench_indexes/usearchwiki_e2e_v2` tree:
  - corpus.f16 (61.55M × 768 f16, row-major, no header)
  - queries.f32 / queries_gt.i32 / query_ids.u64
  - mrl bench_report.json (merged in)

mrl-index headline row is **`mrl-default`** (see
`benchmarking/default_profile.json` / `src/bench_profile.rs`):
  Residual4Bit, nprobe=128, shortlist=1024, funnel=256, warm MmapPrefault, 1T.
Other mrl cells are companions/ablations and must keep their profile id in `label`.

On a ~16 GiB host, FAISS RefineFlat / HNSW32(f32) and kANNolo f16-rerank are
marked N/A (need tens of GB). We stream f16→f32 batches into IVF-PQ64 /
IVF-RaBitQ / IVF-PQ64x4fs only.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

DIMS = 768
VEC_BYTES = DIMS * 2  # f16


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def hardware_specs() -> dict[str, Any]:
    mem_kb = 0
    flags = ""
    model = ""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_kb = int(line.split()[1])
                    break
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name") and not model:
                    model = line.split(":", 1)[1].strip()
                if line.startswith("flags"):
                    flags = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "vcpus": os.cpu_count() or 1,
        "ram_gb": round(mem_kb / (1024 * 1024), 1),
        "cpu_model": model,
        "avx2": "avx2" in flags.split(),
        "avx512f": "avx512f" in flags.split(),
    }


def load_queries(index_dir: Path, nq: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xq = np.fromfile(index_dir / "queries.f32", dtype=np.float32).reshape(-1, DIMS)
    gt = np.fromfile(index_dir / "queries_gt.i32", dtype=np.int32).reshape(-1, 100)
    qids = np.fromfile(index_dir / "query_ids.u64", dtype=np.uint64)
    nq = min(nq, xq.shape[0], gt.shape[0], qids.shape[0])
    return xq[:nq].copy(), gt[:nq].copy(), qids[:nq].copy()


def recall_at(pred: np.ndarray, truth: np.ndarray, self_id: int, k: int) -> float:
    """Canonical k-recall@k (benchmarking/SKILL.md): truth[:k] + symmetric self_id filter."""
    if k <= 0:
        return 0.0
    truths: list[int] = []
    for x in truth.tolist():
        xid = int(x)
        if xid != self_id and xid >= 0 and xid not in truths:
            truths.append(xid)
            if len(truths) == k:
                break
    if not truths:
        return 0.0
    preds: list[int] = []
    for x in pred.tolist():
        xid = int(x)
        if xid != self_id and xid >= 0 and xid not in preds:
            preds.append(xid)
            if len(preds) == k:
                break
    hit = sum(1 for p in preds if p in truths)
    return hit / min(len(truths), k)


def measure(index, xq, gt, qids, topk: int, nprobe: int | None = None, ef: int | None = None):
    import faiss

    faiss.omp_set_num_threads(1)
    if nprobe is not None and hasattr(index, "nprobe"):
        index.nprobe = nprobe
    if ef is not None and hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef
    nq = xq.shape[0]
    for i in range(min(16, nq)):
        index.search(xq[i : i + 1], topk)
    times = []
    r10 = r100 = 0.0
    for i in range(nq):
        t0 = time.perf_counter()
        _d, ids = index.search(xq[i : i + 1], topk)
        times.append((time.perf_counter() - t0) * 1000.0)
        pred = ids[0]
        r10 += recall_at(pred, gt[i], int(qids[i]), 10)
        r100 += recall_at(pred, gt[i], int(qids[i]), 100)
    mean = sum(times) / nq
    return {
        "n_queries": nq,
        "r_at_10": r10 / nq,
        "r_at_100": r100 / nq,
        "latency_mean_ms": mean,
        "qps": 1000.0 / mean if mean > 0 else 0.0,
    }


def iter_f16_batches(corpus: Path, n: int, batch: int):
    with corpus.open("rb") as f:
        done = 0
        while done < n:
            take = min(batch, n - done)
            raw = f.read(take * VEC_BYTES)
            if len(raw) < take * VEC_BYTES:
                raise EOFError(f"corpus truncated at {done}")
            f16 = np.frombuffer(raw, dtype="<f2").reshape(take, DIMS)
            yield np.asarray(f16, dtype=np.float32)
            done += take
            if done % (batch * 50) == 0 or done == n:
                print(f"  streamed {done}/{n}", flush=True)


def train_sample(corpus: Path, n: int, sample_n: int, seed: int = 42) -> np.ndarray:
    """Prefix sample from the start of corpus.f16 (fast; one sequential read)."""
    del seed  # kept for API stability with callers
    sample_n = min(sample_n, n)
    print(f"train sample prefix n={sample_n} …", flush=True)
    out = np.empty((sample_n, DIMS), dtype=np.float32)
    got = 0
    with corpus.open("rb") as f:
        while got < sample_n:
            take = min(8192, sample_n - got)
            raw = f.read(take * VEC_BYTES)
            xb = np.frombuffer(raw, dtype="<f2").reshape(take, DIMS).astype(np.float32)
            out[got : got + take] = xb
            got += take
    print(f"train sample ready ({got})", flush=True)
    return out


def build_faiss(
    kind: str,
    corpus: Path,
    n: int,
    nlist: int,
    sample_n: int,
    batch: int,
    cache: Path,
):
    import faiss

    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        print(f"load {cache}", flush=True)
        return faiss.read_index(str(cache)), float("nan"), cache.stat().st_size / (1024 * 1024)

    xb_train = train_sample(corpus, n, sample_n)
    quantizer = faiss.IndexFlatIP(DIMS)
    if kind == "pq64":
        index = faiss.IndexIVFPQ(quantizer, DIMS, nlist, 64, 8, faiss.METRIC_INNER_PRODUCT)
    elif kind == "pq64x4fs":
        index = faiss.IndexIVFPQFastScan(
            quantizer, DIMS, nlist, 64, 4, faiss.METRIC_INNER_PRODUCT
        )
    elif kind == "rabitq":
        index = faiss.IndexIVFRaBitQ(quantizer, DIMS, nlist, faiss.METRIC_INNER_PRODUCT)
    else:
        raise ValueError(kind)

    faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.perf_counter()
    print(f"train {kind} nlist={nlist} …", flush=True)
    index.train(xb_train)
    del xb_train
    print(f"add {n} vectors …", flush=True)
    for batch_xb in iter_f16_batches(corpus, n, batch):
        index.add(batch_xb)
    build_s = time.perf_counter() - t0
    faiss.omp_set_num_threads(1)
    faiss.write_index(index, str(cache))
    disk_mb = cache.stat().st_size / (1024 * 1024)
    print(f"wrote {cache} ({disk_mb:.1f} MB) build={build_s:.1f}s", flush=True)
    return index, build_s, disk_mb


def merge_mrl_report(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rep = json.loads(path.read_text())
    rows = []
    disk = 0.0
    index_dir = Path(rep.get("build", {}).get("index_dir", path.parent))
    for name in ("blocks.bin", "ivf.json", "eden_prefix.json", "stage2.bin"):
        p = index_dir / name
        if p.exists():
            disk += p.stat().st_size / (1024 * 1024)
    build_s = None
    if rep.get("build"):
        b = rep["build"]
        build_s = float(b.get("build_wall_s") or 0) or None
    for c in rep.get("cells", []):
        label = c["label"]
        is_default = label.startswith("mrl_default_warm_np128")
        if not c.get("mean_stage2_ms") and not c.get("stage2_io"):
            cfg = f"mrl-stage1 (np{c['nprobe']}, sl{c['shortlist']})"
        else:
            cold = "cold pread" if c.get("cold") else "warm"
            pid = "mrl-default" if is_default else (
                "mrl-default-cold" if c.get("cold") else "mrl-index"
            )
            if "np64" in label:
                pid = "mrl-default-np64"
            cfg = (
                f"{pid} (np{c['nprobe']}, sl{c['shortlist']}→{c['funnel']}, {cold}, res4)"
            )
        rows.append(
            {
                "system": "mrl-index",
                "config": cfg,
                "profile_id": "mrl-default" if is_default else label,
                "is_pub_compare_default": is_default,
                "ram_mb": round(disk if "res4" in cfg or "Residual" in cfg else disk - (index_dir / "stage2.bin").stat().st_size / (1024 * 1024) if (index_dir / "stage2.bin").exists() else disk, 1),
                "disk_mb": round(disk, 1),
                "build_s": build_s,
                "r_at_10": c["r_at_10"],
                "r_at_100": c["r_at_100"],
                "latency_mean_ms": c["mean_total_ms"],
                "qps": 1000.0 / c["mean_total_ms"] if c["mean_total_ms"] else 0.0,
                "label": label,
            }
        )
    return rows


def write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    hw = payload.get("hardware", {})
    lines = [
        "# External baselines — USearchWiki 61.55M",
        "",
        f"N={payload.get('n_corpus')} · d={DIMS} · queries={payload.get('n_queries')} · 1T",
        "",
        f"Hardware: {hw.get('vcpus')} vCPUs · {hw.get('ram_gb')} GiB RAM · AVX2={hw.get('avx2')}",
        "",
        "| System | Config (`61M, d=768, 1T`) | RAM (MB) | Disk (MB) | Build (s) | R@10 | R@100 | Mean (ms) | QPS (1T) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def fmt(v, nd=4):
        if v is None:
            return "—"
        try:
            if isinstance(v, float) and v != v:
                return "—"
            return f"{v:.{nd}f}"
        except Exception:
            return str(v)

    for r in sorted(payload["rows"], key=lambda x: (x["system"], x["config"])):
        lines.append(
            "| {sys} | {cfg} | {ram} | {disk} | {build} | {r10} | {r100} | {mean} | {qps} |".format(
                sys=r["system"],
                cfg=r["config"],
                ram=fmt(r.get("ram_mb"), 1),
                disk=fmt(r.get("disk_mb"), 1),
                build=fmt(r.get("build_s"), 1),
                r10=fmt(r.get("r_at_10"), 4),
                r100=fmt(r.get("r_at_100"), 4),
                mean=fmt(r.get("latency_mean_ms"), 3),
                qps=fmt(r.get("qps"), 1),
            )
        )
    # Explicit N/A rows for RAM-impossible configs on this host class.
    for cfg in [
        "IVF-RaBitQ + RefineFlat (needs full f32 refine ~180GB)",
        "IVF-PQ64 + RefineFlat (needs full f32 refine ~180GB)",
        "HNSW32 (f32) (graph+vectors ≫16GB)",
        "kANNolo HNSW-RaBitQ + Rerank(f16) (OOM on ≤16GB)",
        "kANNolo IVF-RaBitQ + Rerank(f16) (~90GB f16 store)",
    ]:
        lines.append(
            f"| N/A | {cfg} | — | — | — | — | — | — | — |"
        )
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, default=Path("bench_indexes/usearchwiki_e2e_v2"))
    ap.add_argument("--out", type=Path, default=Path("bench_results/external_baselines_61m.json"))
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--nlist", type=int, default=16384)
    ap.add_argument("--nprobe", type=int, default=128)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--sample", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--cache-dir", type=Path, default=Path("bench_indexes/external_baselines_61m"))
    ap.add_argument("--only", default="faiss,mrl", help="faiss,mrl")
    ap.add_argument("--skip-pqfs", action="store_true")
    args = ap.parse_args()

    index_dir = args.index_dir
    corpus = index_dir / "corpus.f16"
    if not corpus.exists():
        raise SystemExit(f"missing {corpus} — run omeans_usearchwiki_e2e --build first")

    n = corpus.stat().st_size // VEC_BYTES
    xq, gt, qids = load_queries(index_dir, args.queries)
    print(f"corpus N={n} queries={xq.shape[0]} nlist={args.nlist} nprobe={args.nprobe}", flush=True)
    print(f"hardware={hardware_specs()}", flush=True)

    rows: list[dict[str, Any]] = []
    systems = {s.strip() for s in args.only.split(",") if s.strip()}

    if "mrl" in systems:
        rows.extend(merge_mrl_report(index_dir / "bench_report.json"))

    if "faiss" in systems:
        import faiss

        faiss.omp_set_num_threads(1)
        kinds = [("rabitq", "IVF-RaBitQ (1b)"), ("pq64", "IVF-PQ64")]
        if not args.skip_pqfs:
            kinds.insert(1, ("pq64x4fs", "IVF-PQ64x4fs"))
        for kind, label in kinds:
            try:
                index, build_s, disk_mb = build_faiss(
                    kind,
                    corpus,
                    n,
                    args.nlist,
                    args.sample,
                    args.batch,
                    args.cache_dir / f"faiss_{kind}_nlist{args.nlist}.faiss",
                )
                stats = measure(index, xq, gt, qids, args.topk, nprobe=args.nprobe)
                rows.append(
                    {
                        "system": "FAISS",
                        "config": f"{label} (no rerank, nlist={args.nlist}, nprobe={args.nprobe})",
                        "ram_mb": round(max(rss_mb(), disk_mb), 1),
                        "disk_mb": round(disk_mb, 1),
                        "build_s": build_s,
                        **stats,
                    }
                )
                print(
                    f"{label} R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f}",
                    flush=True,
                )
                del index
            except Exception as e:
                print(f"SKIP {label}: {e}", flush=True)
                rows.append(
                    {
                        "system": "FAISS",
                        "config": f"{label} FAILED: {e}",
                        "ram_mb": None,
                        "disk_mb": None,
                        "build_s": None,
                        "r_at_10": None,
                        "r_at_100": None,
                        "latency_mean_ms": None,
                        "qps": None,
                    }
                )

    payload = {
        "dataset": "unum-cloud/USearchWiki nomic-embed-text-v1.5",
        "n_corpus": n,
        "dims": DIMS,
        "n_queries": int(xq.shape[0]),
        "protocol": {
            "threads": 1,
            "nlist": args.nlist,
            "nprobe": args.nprobe,
            "note": "RefineFlat/HNSW32/kANNolo-rerank N/A on 16GB host for 61M",
        },
        "hardware": hardware_specs(),
        "rows": rows,
    }
    write_report(args.out, payload)


if __name__ == "__main__":
    main()
