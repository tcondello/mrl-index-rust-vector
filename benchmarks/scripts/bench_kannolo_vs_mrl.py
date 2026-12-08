#!/usr/bin/env python3
"""Benchmark tusKANNy/kannolo (native ≥0.18) vs mrl-index on this host.

Datasets:
  - MS MARCO 1M (held-out queries): full IVF-RaBitQ-1b ± Rerank(f16)
  - USearchWiki 61.55M: first-stage only when disk/RAM allow; else record OOM wall

Never commits bench_data/ / bench_indexes/ / bench_results/.
Canonical k-recall@k (truth[:k], optional symmetric self_id filter).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

DIMS = 768


def rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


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
        "ram_gib": round(mem_kb / (1024 * 1024), 2),
        "cpu_model": model,
        "avx2": "avx2" in flags.split(),
        "avx512f": "avx512f" in flags.split(),
        "fma": "fma" in flags.split(),
        "f16c": "f16c" in flags.split(),
    }


def git_sha(repo: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def recall_at(
    pred: np.ndarray,
    truth: np.ndarray,
    k: int,
    self_id: int | None = None,
) -> float:
    """Canonical k-recall@k."""
    truths: list[int] = []
    for x in np.asarray(truth).tolist():
        xid = int(x)
        if self_id is not None and xid == self_id:
            continue
        if xid < 0:
            continue
        if xid not in truths:
            truths.append(xid)
            if len(truths) == k:
                break
    if not truths:
        return 0.0
    preds: list[int] = []
    for x in np.asarray(pred).tolist():
        xid = int(x)
        if self_id is not None and xid == self_id:
            continue
        if xid < 0:
            continue
        if xid not in preds:
            preds.append(xid)
            if len(preds) == k:
                break
    hit = sum(1 for p in preds if p in truths)
    return hit / min(len(truths), k)


def measure(
    search_fn: Callable[[np.ndarray, int], np.ndarray],
    xq: np.ndarray,
    gt: np.ndarray,
    *,
    topk: int,
    qids: np.ndarray | None,
    warmup: int = 50,
) -> dict[str, Any]:
    nq = xq.shape[0]
    for i in range(min(warmup, nq)):
        search_fn(xq[i], topk)
    times: list[float] = []
    r10 = r100 = 0.0
    for i in range(nq):
        t0 = time.perf_counter()
        ids = search_fn(xq[i], topk)
        times.append((time.perf_counter() - t0) * 1000.0)
        self_id = int(qids[i]) if qids is not None else None
        truth = gt[i]
        r10 += recall_at(ids, truth, 10, self_id)
        r100 += recall_at(ids, truth, 100, self_id)
    mean = float(np.mean(times))
    return {
        "n_queries": nq,
        "r_at_10": r10 / nq,
        "r_at_100": r100 / nq,
        "latency_mean_ms": mean,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "qps": 1000.0 / mean if mean > 0 else 0.0,
    }


def load_msmarco_1m(data_dir: Path, nq: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Return (xb_mmap, xq, neighbors_list, gt_array)."""
    manifest = json.loads((data_dir / "manifest.json").read_text())
    n = int(manifest["n"])
    dims = int(manifest["dims"])
    assert dims == DIMS
    xb = np.memmap(data_dir / "embeddings.bin", dtype=np.float32, mode="r", shape=(n, dims))
    xq = np.fromfile(data_dir / "query_embeddings.bin", dtype=np.float32).reshape(-1, dims)
    neighbors: list[list[int]] = []
    with (data_dir / "neighbors.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            ids = obj.get("neighbor_row_ids") or obj.get("neighbors") or []
            neighbors.append([int(x) for x in ids])
    nq = min(nq, xq.shape[0], len(neighbors))
    xq = np.ascontiguousarray(xq[:nq])
    neighbors = neighbors[:nq]
    # pad/truncate to 100 for array form
    gt = np.full((nq, 100), -1, dtype=np.int32)
    for i, row in enumerate(neighbors):
        take = min(100, len(row))
        gt[i, :take] = row[:take]
    return xb, xq, gt, neighbors


def run_kannolo_1m(
    *,
    data_dir: Path,
    cache_dir: Path,
    nlist: int,
    nprobe: int,
    nq: int,
    topk: int,
    threads: int,
    with_rerank: bool,
) -> list[dict[str, Any]]:
    import kannolo

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    cache_dir.mkdir(parents=True, exist_ok=True)

    xb_mm, xq, gt, _ = load_msmarco_1m(data_dir, nq)
    print(
        f"MS MARCO 1M: N={xb_mm.shape[0]} Q={xq.shape[0]} nlist={nlist} nprobe={nprobe} "
        f"threads={threads} kannolo={getattr(kannolo, '__version__', '?')} "
        f"features={sorted(kannolo.compiled_features())}",
        flush=True,
    )

    # Materialize contiguous f32 for build (1M ≈ 2.9 GiB — fits this host).
    print("materializing corpus f32 for kannolo.build …", flush=True)
    rss0 = rss_mb()
    xb = np.ascontiguousarray(xb_mm)
    rows: list[dict[str, Any]] = []

    def maybe_load(path: Path):
        return kannolo.load(str(path)) if path.exists() else None

    # --- IVF-RaBitQ-1b (no rerank) ---
    path = cache_dir / f"kannolo_ivf_rabitq1b_nlist{nlist}.kannolo"
    print(f"kANNolo IVF-RaBitQ-1b → {path}", flush=True)
    t0 = time.perf_counter()
    idx = maybe_load(path)
    if idx is None:
        idx = kannolo.build(
            xb,
            metric="ip",
            encoder=kannolo.RaBitQ(bits=1),
            index=kannolo.IVF(n_lists=nlist, spherical=True),
        )
        idx.save(str(path))
        build_s = time.perf_counter() - t0
    else:
        build_s = None
    disk_mib = path.stat().st_size / (1024 * 1024)
    # Clean-ish query RSS delta after load
    rss_after = rss_mb()
    ram_mib = max(idx.nbytes / (1024 * 1024), disk_mib)

    def search_1st(q, k):
        _d, ids = idx.search(q, k=k, nprobe=nprobe, num_threads=threads)
        return ids

    stats = measure(search_1st, xq, gt, topk=topk, qids=None)
    rows.append(
        {
            "system": "kANNolo",
            "config": f"IVF-RaBitQ-1b (no rerank, nlist={nlist}, nprobe={nprobe})",
            "threads": threads,
            "disk_mib": disk_mib,
            "ram_mib": ram_mib,
            "nbytes": idx.nbytes,
            "build_s": build_s,
            "peak_rss_mb_process": rss_after,
            "rss_delta_mb": rss_after - rss0,
            **stats,
        }
    )
    print(
        f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms "
        f"qps={stats['qps']:.1f} disk={disk_mib:.1f} MiB",
        flush=True,
    )
    del idx

    if with_rerank:
        # One on-disk two-stage index; vary k_candidates at search time only.
        path = cache_dir / f"kannolo_ivf_rabitq1b_rerank_f16_nlist{nlist}.kannolo"
        # Prefer shared path; fall back to earlier k256 artifact if present.
        legacy = cache_dir / f"kannolo_ivf_rabitq1b_rerank_f16_k256_nlist{nlist}.kannolo"
        load_path = path if path.exists() else legacy
        print(f"kANNolo IVF-RaBitQ-1b + Rerank(f16) → {load_path}", flush=True)
        t0 = time.perf_counter()
        idx = maybe_load(load_path)
        if idx is None:
            idx = kannolo.build(
                xb,
                metric="ip",
                encoder=kannolo.RaBitQ(bits=1),
                index=kannolo.IVF(n_lists=nlist, spherical=True),
                rerank=kannolo.Rerank(kannolo.Plain("f16")),
            )
            idx.save(str(path))
            build_s = time.perf_counter() - t0
            load_path = path
        else:
            build_s = float("nan")
        disk_mib = load_path.stat().st_size / (1024 * 1024)
        ram_mib = max(idx.nbytes / (1024 * 1024), disk_mib)

        for k_cand in (256, 1024):

            def make_search(index, kc):
                def _s(q, k):
                    _d, ids = index.search(
                        q, k=k, nprobe=nprobe, k_candidates=kc, num_threads=threads
                    )
                    return ids

                return _s

            stats = measure(make_search(idx, k_cand), xq, gt, topk=topk, qids=None)
            rows.append(
                {
                    "system": "kANNolo",
                    "config": (
                        f"IVF-RaBitQ-1b + Rerank(f16) "
                        f"(k_cand={k_cand}, nlist={nlist}, nprobe={nprobe})"
                    ),
                    "threads": threads,
                    "disk_mib": disk_mib,
                    "ram_mib": ram_mib,
                    "nbytes": idx.nbytes,
                    "build_s": build_s,
                    **stats,
                }
            )
            print(
                f"  k_cand={k_cand} R@10={stats['r_at_10']:.4f} "
                f"mean={stats['latency_mean_ms']:.3f} ms qps={stats['qps']:.1f}",
                flush=True,
            )
        del idx

    return rows


def assess_61m_wall(corpus_f16: Path, free_gib: float) -> dict[str, Any]:
    """kANNolo dense build currently needs contiguous f32 (≈176 GiB for 61.55M×768)."""
    n = 61_550_610
    f32_gib = n * DIMS * 4 / (1024**3)
    return {
        "system": "kANNolo",
        "config": "IVF-RaBitQ-1b build from USearchWiki corpus.f16",
        "status": "OOM-B / disk wall",
        "reason": (
            "kannolo.build(dense) requires a contiguous f32 (n,d) array or .npy; "
            f"materializing 61.55M×768 f32 needs ≈{f32_gib:.1f} GiB disk/RAM. "
            f"Host free disk ≈{free_gib:.1f} GiB; zero-swap RAM=15.6 GiB. "
            "Rerank(f16) alone would need ≈90 GiB. First-stage FAISS IVF-RaBitQ "
            "and mrl-index Int8 ParallelPread remain the runnable 61M baselines."
        ),
        "corpus_f16_exists": corpus_f16.is_file(),
        "f32_materialize_gib": round(f32_gib, 1),
        "free_disk_gib": round(free_gib, 1),
    }


def free_disk_gib(path: Path = Path("/")) -> float:
    st = os.statvfs(path)
    return (st.f_bavail * st.f_frsize) / (1024**3)


def load_mrl_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        # usearchwiki / retrieval report shapes
        if "cells" in d:
            for c in d["cells"]:
                rows.append(
                    {
                        "system": "mrl-index",
                        "config": (
                            f"{c.get('stage2_mode', '?')} {c.get('label')} "
                            f"(np{c.get('nprobe')}/sl{c.get('shortlist')})"
                        ),
                        "source": str(p),
                        "r_at_10": c.get("r_at_10"),
                        "r_at_100": c.get("r_at_100"),
                        "latency_mean_ms": c.get("mean_total_ms"),
                        "qps": c.get("qps"),
                        "ram_mib": c.get("query_ram_mib"),
                        "disk_mib": c.get("disk_mib"),
                    }
                )
        elif "reranked_recall_at_10" in d:
            total = 0.0
            for k in (
                "mean_plan_ms",
                "mean_centroid_ms",
                "mean_scan_ms",
                "mean_stage2_ms",
                "mean_fsst_fetch_ms",
                "mean_exact_rerank_ms",
            ):
                if d.get(k) is not None:
                    total += float(d[k])
            rows.append(
                {
                    "system": "mrl-index",
                    "config": d.get("label", p.name),
                    "source": str(p),
                    "r_at_10": d.get("reranked_recall_at_10"),
                    "r_at_100": d.get("reranked_recall_at_100"),
                    "latency_mean_ms": total if total > 0 else d.get("mean_scan_ms"),
                    "scan_ms": d.get("mean_scan_ms"),
                    "stage2_ms": d.get("mean_stage2_ms"),
                    "fsst_fetch_ms": d.get("mean_fsst_fetch_ms"),
                    "qps": 1000.0 / total if total > 0 else None,
                }
            )
    return rows


def write_report(
    out_md: Path,
    *,
    meta: dict[str, Any],
    rows_1m: list[dict[str, Any]],
    rows_mrl_1m: list[dict[str, Any]],
    wall_61m: dict[str, Any],
    rows_mrl_61m: list[dict[str, Any]],
    faiss_61m: dict[str, Any] | None,
) -> None:
    lines: list[str] = []
    lines.append("# kANNolo (native ≥0.18) vs mrl-index")
    lines.append("")
    lines.append(
        f"**Hardware:** {meta['vcpus']} vCPUs · {meta['ram_gib']} GiB RAM · "
        f"`{meta['cpu_model']}` · AVX2={meta['avx2']}"
    )
    lines.append(
        f"**Commit:** `{meta['git_sha']}` · **kannolo:** {meta['kannolo_version']} "
        f"(source build, `RUSTFLAGS=-C target-cpu=native`) · features={meta['kannolo_features']}"
    )
    lines.append(
        f"**Recall:** canonical `k-recall@k` (`truth[:k]`, dedup"
        f"{', symmetric self_id' if meta.get('self_hit') else ''})"
    )
    lines.append("")
    lines.append("## MS MARCO 1M (held-out queries, Q=1000, nlist=1024)")
    lines.append("")
    lines.append(
        "| System | Config | Threads | Disk (MiB) | R@10 | R@100 | Mean (ms) | p99 (ms) | QPS |"
    )
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows_1m + rows_mrl_1m:
        lines.append(
            "| {system} | {config} | {threads} | {disk} | {r10} | {r100} | {mean} | {p99} | {qps} |".format(
                system=r.get("system"),
                config=r.get("config"),
                threads=r.get("threads", "—"),
                disk=f"{r['disk_mib']:.1f}" if r.get("disk_mib") is not None else "—",
                r10=f"{r['r_at_10']:.4f}" if r.get("r_at_10") is not None else "—",
                r100=f"{r['r_at_100']:.4f}" if r.get("r_at_100") is not None else "—",
                mean=f"{r['latency_mean_ms']:.3f}" if r.get("latency_mean_ms") is not None else "—",
                p99=f"{r['p99_ms']:.3f}" if r.get("p99_ms") is not None else "—",
                qps=f"{r['qps']:.1f}" if r.get("qps") is not None else "—",
            )
        )
    lines.append("")
    lines.append("## USearchWiki 61.55M")
    lines.append("")
    lines.append(
        f"**kANNolo status:** `{wall_61m['status']}` — {wall_61m['reason']}"
    )
    lines.append("")
    lines.append(
        "| System | Config | Threads | R@10 | Mean (ms) | QPS | Notes |"
    )
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | :--- |")
    lines.append(
        f"| kANNolo | IVF-RaBitQ-1b (+ optional Rerank f16) | — | — | — | — | "
        f"**{wall_61m['status']}** (need ~{wall_61m['f32_materialize_gib']} GiB f32) |"
    )
    if faiss_61m:
        lines.append(
            "| FAISS | {cfg} | {th} | {r10:.4f} | {mean:.3f} | {qps:.1f} | prior/this VM |".format(
                cfg=faiss_61m.get("config", "IVF-RaBitQ (1b)"),
                th=faiss_61m.get("threads", "1T/4T"),
                r10=faiss_61m["r_at_10"],
                mean=faiss_61m["latency_mean_ms"],
                qps=faiss_61m["qps"],
            )
        )
    for r in rows_mrl_61m:
        lines.append(
            "| {system} | {config} | {th} | {r10} | {mean} | {qps} | from prior Xeon scorecard |".format(
                system=r.get("system"),
                config=r.get("config"),
                th=r.get("threads", "4T"),
                r10=f"{r['r_at_10']:.4f}" if r.get("r_at_10") is not None else "—",
                mean=f"{r['latency_mean_ms']:.3f}" if r.get("latency_mean_ms") is not None else "—",
                qps=f"{r['qps']:.1f}" if r.get("qps") is not None else "—",
            )
        )
    lines.append("")
    lines.append("## Headline")
    lines.append("")
    lines.append(
        "- On **1M**, compare kANNolo IVF-RaBitQ-1b (± f16 rerank) directly to "
        "`mrl-index` Int8 `ParallelPread` under the same queries/GT."
    )
    lines.append(
        "- On **61.55M / 15.6 GiB**, kANNolo dense build hits a hard **f32 materialize wall** "
        "(~176 GiB); mrl Int8 stays queryable at ~4 GiB via ParallelPread."
    )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--msmarco-dir", type=Path, default=Path("data/msmarco_gemma2/1m_bin"))
    ap.add_argument(
        "--kannolo-cache",
        type=Path,
        default=Path("bench_indexes/kannolo_vs_mrl_1m"),
    )
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--nprobe", type=int, default=128)
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--with-rerank", action="store_true", default=True)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("bench_results/kannolo_vs_mrl.json"),
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        default=Path("bench_results/kannolo_vs_mrl.md"),
    )
    args = ap.parse_args()
    with_rerank = args.with_rerank and not args.no_rerank

    import importlib.metadata
    import kannolo

    try:
        kannolo_ver = importlib.metadata.version("kannolo")
    except Exception:
        kannolo_ver = getattr(kannolo, "__version__", "unknown")

    hw = hardware_specs()
    meta = {
        **hw,
        "git_sha": git_sha(args.repo),
        "kannolo_version": kannolo_ver,
        "kannolo_features": sorted(kannolo.compiled_features()),
        "kannolo_file": kannolo.__file__,
        "self_hit": False,
        "dataset_1m": "msmarco-gemma2-1m",
    }

    rows_1m = run_kannolo_1m(
        data_dir=args.msmarco_dir,
        cache_dir=args.kannolo_cache,
        nlist=args.nlist,
        nprobe=args.nprobe,
        nq=args.nq,
        topk=args.topk,
        threads=args.threads,
        with_rerank=with_rerank,
    )

    rows_mrl_1m = load_mrl_rows(
        [
            args.repo / "bench_results/msmarco_1m_int8_fsst_canonical.json",
        ]
    )
    for r in rows_mrl_1m:
        r["threads"] = "4T prior"
        r["disk_mib"] = None

    wall = assess_61m_wall(
        args.repo / "bench_indexes/usearchwiki_e2e_v2/corpus.f16",
        free_disk_gib(),
    )
    rows_mrl_61m = load_mrl_rows(
        [
            args.repo / "bench_results/bench_report_int8_4t_xeon.json",
            args.repo / "bench_results/bench_report_full4bit_4t_xeon.json",
        ]
    )
    # Keep only headline cold_pread np64/sl1024 cells
    rows_mrl_61m = [
        r
        for r in rows_mrl_61m
        if "cold_pread_np64_sl1024" in str(r.get("config", ""))
    ]
    for r in rows_mrl_61m:
        r["threads"] = "4T"

    faiss_path = args.repo / "bench_results/faiss_rabitq_61m_4t.json"
    faiss_61m = json.loads(faiss_path.read_text()) if faiss_path.is_file() else None
    # Prefer batch headline fields already on the object
    if faiss_61m and "batch" in faiss_61m:
        faiss_61m = {
            "config": faiss_61m.get("config") + " batch 4T",
            "threads": "4T",
            "r_at_10": faiss_61m["batch"]["r_at_10"],
            "latency_mean_ms": faiss_61m["batch"]["latency_mean_ms"],
            "qps": faiss_61m["batch"]["qps"],
        }

    payload = {
        "meta": meta,
        "msmarco_1m": rows_1m,
        "mrl_1m": rows_mrl_1m,
        "usearchwiki_61m_kannolo_wall": wall,
        "mrl_61m": rows_mrl_61m,
        "faiss_61m": faiss_61m,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_report(
        args.out_md,
        meta=meta,
        rows_1m=rows_1m,
        rows_mrl_1m=rows_mrl_1m,
        wall_61m=wall,
        rows_mrl_61m=rows_mrl_61m,
        faiss_61m=faiss_61m,
    )
    print(f"wrote {args.out_json}", flush=True)
    print(f"wrote {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
