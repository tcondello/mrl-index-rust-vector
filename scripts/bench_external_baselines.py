#!/usr/bin/env python3
"""Fair 1M external baselines: mrl-index vs FAISS vs kANNolo.

Protocol (apples-to-apples):
  - Single-thread query latency / QPS: OMP_NUM_THREADS=1, faiss.omp_set_num_threads(1),
    RAYON_NUM_THREADS=1, one-query-at-a-time loop.
  - Report Index RAM RSS (MB), On-Disk Size (MB), Effective B/vec (RAM + Total), Build (s).
  - FAISS: 1st-stage IVF-PQ64 / IVF-PQ64x4fs / IVF-RaBitQ; two-stage IndexRefineFlat
    (k_cand ∈ {256,1024}) over IVF-PQ64 and IVF-RaBitQ; HNSW32(f32) upper bound.
  - kANNolo: native RUSTFLAGS build; IVF-PQ64 / IVF-RaBitQ-1b; two-stage RaBitQ+Rerank(f16)
    and HNSW-RaBitQ+Rerank(f16) with k_cand ∈ {256,1024}.
  - mrl-index headline = **mrl-default** (benchmarking/default_profile.json):
    Residual4Bit, nprobe=128, sl=1024→256, warm MmapPrefault, 1T.
    Companions: np64 sensitivity, cold pread, stage1 ablation.

Never commits bench_data/ / bench_indexes/ / bench_results/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

# ---------------------------------------------------------------------------
# Env / helpers
# ---------------------------------------------------------------------------

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")


def rss_mb() -> float:
    # Linux: Ru_maxrss is kilobytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def current_rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss_mb()


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            try:
                if fp.is_symlink():
                    # Count the target size once for on-disk footprint of the logical index.
                    total += fp.resolve().stat().st_size
                else:
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def load_f32_matrix(path: Path, dims: int, mmap: bool = True) -> np.ndarray:
    if mmap:
        raw = np.memmap(path, dtype=np.float32, mode="r")
    else:
        raw = np.fromfile(path, dtype=np.float32)
    assert raw.size % dims == 0, f"{path} size {raw.size} not divisible by {dims}"
    return raw.reshape(-1, dims)


def load_neighbors(path: Path, nq: int, k: int = 100) -> list[list[int]]:
    out: list[list[int]] = []
    with path.open() as f:
        for i, line in enumerate(f):
            if i >= nq:
                break
            line = line.strip()
            if not line:
                out.append([])
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                ids = (
                    obj.get("neighbor_row_ids")
                    or obj.get("neighbors")
                    or obj.get("ids")
                    or obj.get("nn")
                    or []
                )
            else:
                ids = obj
            out.append([int(x) for x in ids[:k]])
    return out


def recall_at(truth: list[int], pred: list[int], k: int, self_id: int | None = None) -> float:
    """Canonical k-recall@k: truth[:k] + optional symmetric self_id filter + dedup."""
    if k <= 0:
        return 0.0
    truths: list[int] = []
    for x in truth:
        xid = int(x)
        if self_id is not None and xid == self_id:
            continue
        if xid >= 0 and xid not in truths:
            truths.append(xid)
            if len(truths) == k:
                break
    if not truths:
        return 0.0
    preds: list[int] = []
    for x in pred:
        xid = int(x)
        if self_id is not None and xid == self_id:
            continue
        if xid >= 0 and xid not in preds:
            preds.append(xid)
            if len(preds) == k:
                break
    hit = sum(1 for p in preds if p in truths)
    return hit / min(len(truths), k)


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = int(round(p * (len(s) - 1)))
    return s[min(idx, len(s) - 1)]


def measure_search(
    search_fn: Callable[[np.ndarray, int], Any],
    queries: np.ndarray,
    neighbors: list[list[int]],
    topk: int,
    warmup: int = 16,
) -> dict[str, Any]:
    nq = queries.shape[0]
    for i in range(min(warmup, nq)):
        search_fn(queries[i : i + 1], topk)

    times_ms: list[float] = []
    r10 = 0.0
    r100 = 0.0
    for i in range(nq):
        t0 = time.perf_counter()
        ids = search_fn(queries[i : i + 1], topk)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        row = ids[0]
        pred = row.tolist() if hasattr(row, "tolist") else list(row)
        pred = [int(x) for x in pred if int(x) >= 0]
        r10 += recall_at(neighbors[i], pred, 10)
        r100 += recall_at(neighbors[i], pred, 100)
    inv = float(nq)
    mean = sum(times_ms) / inv
    return {
        "n_queries": nq,
        "r_at_10": r10 / inv,
        "r_at_100": r100 / inv,
        "latency_mean_ms": mean,
        "latency_p50_ms": percentile(times_ms, 0.50),
        "latency_p99_ms": percentile(times_ms, 0.99),
        "qps": 1000.0 / mean if mean > 0 else 0.0,
    }


def hardware_specs() -> dict[str, Any]:
    vcpus = os.cpu_count() or 1
    mem_kb = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_kb = int(line.split()[1])
                    break
    except OSError:
        pass
    flags = ""
    model = ""
    try:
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
        "vcpus": vcpus,
        "ram_gb": round(mem_kb / (1024 * 1024), 1),
        "cpu_model": model,
        "avx2": "avx2" in flags.split(),
        "avx512f": "avx512f" in flags.split(),
    }


def row(
    system: str,
    config: str,
    *,
    ram_mb: float,
    disk_mb: float,
    build_s: float,
    n_vectors: int,
    stats: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bpv_ram = (ram_mb * 1024 * 1024) / max(n_vectors, 1)
    bpv_disk = (disk_mb * 1024 * 1024) / max(n_vectors, 1)
    out = {
        "system": system,
        "config": config,
        "ram_mb": round(ram_mb, 1),
        "disk_mb": round(disk_mb, 1),
        "build_s": round(build_s, 2),
        "bytes_per_vec_ram": round(bpv_ram, 1),
        "bytes_per_vec_disk": round(bpv_disk, 1),
        **stats,
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# FAISS
# ---------------------------------------------------------------------------


def run_faiss_cells(
    xb: np.ndarray,
    xq: np.ndarray,
    neighbors: list[list[int]],
    *,
    nlist: int,
    nprobe: int,
    topk: int,
    cache_dir: Path,
    skip_hnsw: bool,
    skip_refine: bool,
    k_cands: list[int],
) -> list[dict[str, Any]]:
    import faiss

    faiss.omp_set_num_threads(1)
    cache_dir.mkdir(parents=True, exist_ok=True)
    d = xb.shape[1]
    n = xb.shape[0]
    # FAISS train/add prefer a writable contiguous buffer.
    print("materializing corpus for FAISS (may take a minute) …", flush=True)
    xb_host = np.ascontiguousarray(xb, dtype=np.float32)
    rows: list[dict[str, Any]] = []

    def build_ivfpq(m: int = 64, nbits: int = 8):
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(
            quantizer, d, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT
        )
        t0 = time.perf_counter()
        # Allow multi-thread build; query stays 1T.
        faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
        index.train(xb_host)
        index.add(xb_host)
        build_s = time.perf_counter() - t0
        faiss.omp_set_num_threads(1)
        return index, build_s

    def build_ivfpq_fastscan(m: int = 64, nbits: int = 4):
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQFastScan(
            quantizer, d, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT
        )
        t0 = time.perf_counter()
        faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
        index.train(xb_host)
        index.add(xb_host)
        build_s = time.perf_counter() - t0
        faiss.omp_set_num_threads(1)
        return index, build_s

    def build_ivf_rabitq():
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFRaBitQ(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        t0 = time.perf_counter()
        faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
        index.train(xb_host)
        index.add(xb_host)
        build_s = time.perf_counter() - t0
        faiss.omp_set_num_threads(1)
        return index, build_s

    def persist_and_rss(index, path: Path):
        faiss.write_index(index, str(path))
        disk_mb = path.stat().st_size / (1024 * 1024)
        # Reload to measure resident index without training scratch.
        del index
        gc.collect()
        before = current_rss_mb()
        loaded = faiss.read_index(str(path))
        after = current_rss_mb()
        ram_mb = max(after - before, disk_mb * 0.5)  # floor: at least half disk
        # Prefer peak delta; if tiny (shared pages), fall back to disk size as RAM proxy for mmap-ish.
        if after - before < 1.0:
            ram_mb = disk_mb
        return loaded, ram_mb, disk_mb

    # --- IVF-PQ64 ---
    print("FAISS IVF-PQ64 …", flush=True)
    pq_path = cache_dir / "faiss_ivf_pq64.faiss"
    if pq_path.exists():
        index = faiss.read_index(str(pq_path))
        build_s = -1.0
        disk_mb = pq_path.stat().st_size / (1024 * 1024)
        before = current_rss_mb()
        _ = index.ntotal
        ram_mb = max(current_rss_mb() - before, disk_mb)
        print(f"  loaded cache {pq_path} ({disk_mb:.1f} MB)", flush=True)
    else:
        index, build_s = build_ivfpq(64, 8)
        index, ram_mb, disk_mb = persist_and_rss(index, pq_path)
    index.nprobe = nprobe

    def search_pq(q, k):
        _d, ids = index.search(q, k)
        return ids

    stats = measure_search(search_pq, xq, neighbors, topk)
    rows.append(
        row(
            "FAISS",
            f"IVF-PQ64 (1st-stage, nlist={nlist}, nprobe={nprobe})",
            ram_mb=ram_mb,
            disk_mb=disk_mb,
            build_s=build_s if build_s >= 0 else float("nan"),
            n_vectors=n,
            stats=stats,
        )
    )
    print(
        f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms",
        flush=True,
    )
    pq_base = index  # keep for refine

    # --- IVF-PQ64x4fs ---
    print("FAISS IVF-PQ64x4fs …", flush=True)
    fs_path = cache_dir / "faiss_ivf_pq64x4fs.faiss"
    try:
        if fs_path.exists():
            fs_index = faiss.read_index(str(fs_path))
            fs_build = -1.0
            fs_disk = fs_path.stat().st_size / (1024 * 1024)
            before = current_rss_mb()
            _ = fs_index.ntotal
            fs_ram = max(current_rss_mb() - before, fs_disk)
        else:
            fs_index, fs_build = build_ivfpq_fastscan(64, 4)
            fs_index, fs_ram, fs_disk = persist_and_rss(fs_index, fs_path)
        fs_index.nprobe = nprobe

        def search_fs(q, k):
            _d, ids = fs_index.search(q, k)
            return ids

        stats = measure_search(search_fs, xq, neighbors, topk)
        rows.append(
            row(
                "FAISS",
                f"IVF-PQ64x4fs (1st-stage, nlist={nlist}, nprobe={nprobe})",
                ram_mb=fs_ram,
                disk_mb=fs_disk,
                build_s=fs_build if fs_build >= 0 else float("nan"),
                n_vectors=n,
                stats=stats,
            )
        )
        print(
            f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms",
            flush=True,
        )
        del fs_index
        gc.collect()
    except Exception as e:
        print(f"  SKIP IVF-PQ64x4fs: {e}", flush=True)

    # --- IVF-RaBitQ ---
    print("FAISS IVF-RaBitQ …", flush=True)
    rq_path = cache_dir / "faiss_ivf_rabitq.faiss"
    if rq_path.exists():
        rq = faiss.read_index(str(rq_path))
        rq_build = -1.0
        rq_disk = rq_path.stat().st_size / (1024 * 1024)
        before = current_rss_mb()
        _ = rq.ntotal
        rq_ram = max(current_rss_mb() - before, rq_disk)
    else:
        rq, rq_build = build_ivf_rabitq()
        rq, rq_ram, rq_disk = persist_and_rss(rq, rq_path)
    rq.nprobe = nprobe

    def search_rq(q, k):
        _d, ids = rq.search(q, k)
        return ids

    stats = measure_search(search_rq, xq, neighbors, topk)
    rows.append(
        row(
            "FAISS",
            f"IVF-RaBitQ (1b) (no rerank, nlist={nlist}, nprobe={nprobe})",
            ram_mb=rq_ram,
            disk_mb=rq_disk,
            build_s=rq_build if rq_build >= 0 else float("nan"),
            n_vectors=n,
            stats=stats,
        )
    )
    print(
        f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms",
        flush=True,
    )

    # --- RefineFlat two-stage ---
    if not skip_refine:
        pq_build_for_refine = build_s if build_s and build_s > 0 else 0.0
        rq_build_for_refine = rq_build if rq_build and rq_build > 0 else 0.0
        for label, base_build, base_disk, base_path in [
            ("IVF-PQ64", pq_build_for_refine, disk_mb, pq_path),
            ("IVF-RaBitQ (1b)", rq_build_for_refine, rq_disk, rq_path),
        ]:
            for k_cand in k_cands:
                print(f"FAISS {label} + RefineFlat k_cand={k_cand} …", flush=True)
                # IndexRefineFlat(base, xb_ptr) owns a flat copy of xb.
                t0 = time.perf_counter()
                base_clone = faiss.read_index(str(base_path))
                base_clone.nprobe = nprobe
                refined = faiss.IndexRefineFlat(base_clone, faiss.swig_ptr(xb_host))
                # k_factor such that base retrieves ~k_cand when searching topk.
                refined.k_factor = max(float(k_cand) / float(topk), 1.0)
                refine_build = time.perf_counter() - t0
                total_build = float(base_build) + refine_build

                ref_path = cache_dir / (
                    f"faiss_refine_{label.replace(' ', '_').replace('(', '').replace(')', '')}_k{k_cand}.faiss"
                )
                # Live RSS (includes xb_host + refine flat copy).
                ram_mb = current_rss_mb()
                # Disk: base on disk + full f32 vectors for refine.
                disk_mb_r = base_disk + (n * d * 4) / (1024 * 1024)

                def make_search(idx, kf):
                    def _s(q, k):
                        idx.k_factor = max(float(kf) / float(k), 1.0)
                        _d, ids = idx.search(q, k)
                        return ids

                    return _s

                stats = measure_search(make_search(refined, k_cand), xq, neighbors, topk)
                rows.append(
                    row(
                        "FAISS",
                        f"{label} + RefineFlat (k={k_cand}, nprobe={nprobe})",
                        ram_mb=ram_mb,
                        disk_mb=disk_mb_r,
                        build_s=total_build,
                        n_vectors=n,
                        stats=stats,
                        extra={"k_cand": k_cand, "refine_path": str(ref_path)},
                    )
                )
                print(
                    f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms",
                    flush=True,
                )
                del refined, base_clone
                gc.collect()

    del pq_base, rq
    gc.collect()

    # --- HNSW32 f32 ---
    if not skip_hnsw:
        print("FAISS HNSW32 (f32) …", flush=True)
        hnsw_path = cache_dir / "faiss_hnsw32.faiss"
        if hnsw_path.exists():
            hnsw = faiss.read_index(str(hnsw_path))
            hnsw_build = -1.0
            hnsw_disk = hnsw_path.stat().st_size / (1024 * 1024)
            before = current_rss_mb()
            _ = hnsw.ntotal
            hnsw_ram = max(current_rss_mb() - before, hnsw_disk)
        else:
            hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
            hnsw.hnsw.efConstruction = 200
            t0 = time.perf_counter()
            faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
            hnsw.add(xb_host)
            hnsw_build = time.perf_counter() - t0
            faiss.omp_set_num_threads(1)
            faiss.write_index(hnsw, str(hnsw_path))
            hnsw_disk = hnsw_path.stat().st_size / (1024 * 1024)
            hnsw_ram = current_rss_mb()
        hnsw.hnsw.efSearch = 64

        def search_hnsw(q, k):
            _d, ids = hnsw.search(q, k)
            return ids

        stats = measure_search(search_hnsw, xq, neighbors, topk)
        rows.append(
            row(
                "FAISS",
                "HNSW32 (f32, efSearch=64)",
                ram_mb=hnsw_ram,
                disk_mb=hnsw_disk,
                build_s=hnsw_build if hnsw_build >= 0 else float("nan"),
                n_vectors=n,
                stats=stats,
            )
        )
        print(
            f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms",
            flush=True,
        )
        del hnsw
        gc.collect()

    del xb_host
    gc.collect()
    return rows


# ---------------------------------------------------------------------------
# kANNolo
# ---------------------------------------------------------------------------


def run_kannolo_cells(
    xb: np.ndarray,
    xq: np.ndarray,
    neighbors: list[list[int]],
    *,
    nlist: int,
    nprobe: int,
    topk: int,
    cache_dir: Path,
    k_cands: list[int],
    skip_hnsw: bool,
) -> list[dict[str, Any]]:
    import kannolo

    cache_dir.mkdir(parents=True, exist_ok=True)
    n, d = xb.shape
    print("materializing corpus for kANNolo …", flush=True)
    xb_host = np.ascontiguousarray(xb, dtype=np.float32)
    rows: list[dict[str, Any]] = []

    def try_load(path: Path):
        if path.exists():
            return kannolo.load(str(path))
        return None

    # IVF-PQ64
    print("kANNolo IVF-PQ64 …", flush=True)
    pq_path = cache_dir / "kannolo_ivf_pq64.kannolo"
    t0 = time.perf_counter()
    idx = try_load(pq_path)
    if idx is None:
        idx = kannolo.build(
            xb_host,
            metric="ip",
            encoder=kannolo.PQ(subspaces=64),
            index=kannolo.IVF(n_lists=nlist, spherical=True),
        )
        idx.save(str(pq_path))
        build_s = time.perf_counter() - t0
    else:
        build_s = float("nan")
    disk_mb = pq_path.stat().st_size / (1024 * 1024)
    ram_mb = max(idx.nbytes / (1024 * 1024), disk_mb)

    def search_pq(q, k):
        _d, ids = idx.search(q, k=k, nprobe=nprobe)
        return ids

    stats = measure_search(search_pq, xq, neighbors, topk)
    rows.append(
        row(
            "kANNolo",
            f"IVF-PQ64 (1st-stage, nlist={nlist}, nprobe={nprobe})",
            ram_mb=ram_mb,
            disk_mb=disk_mb,
            build_s=build_s,
            n_vectors=n,
            stats=stats,
            extra={"compiled_features": sorted(kannolo.compiled_features())},
        )
    )
    print(f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms", flush=True)
    del idx
    gc.collect()

    # IVF-RaBitQ-1b
    print("kANNolo IVF-RaBitQ-1b …", flush=True)
    rq_path = cache_dir / "kannolo_ivf_rabitq1b.kannolo"
    t0 = time.perf_counter()
    idx = try_load(rq_path)
    if idx is None:
        idx = kannolo.build(
            xb_host,
            metric="ip",
            encoder=kannolo.RaBitQ(bits=1),
            index=kannolo.IVF(n_lists=nlist, spherical=True),
        )
        idx.save(str(rq_path))
        build_s = time.perf_counter() - t0
    else:
        build_s = float("nan")
    disk_mb = rq_path.stat().st_size / (1024 * 1024)
    ram_mb = max(idx.nbytes / (1024 * 1024), disk_mb)

    def search_rq(q, k):
        _d, ids = idx.search(q, k=k, nprobe=nprobe)
        return ids

    stats = measure_search(search_rq, xq, neighbors, topk)
    rows.append(
        row(
            "kANNolo",
            f"IVF-RaBitQ-1b (no rerank, nlist={nlist}, nprobe={nprobe})",
            ram_mb=ram_mb,
            disk_mb=disk_mb,
            build_s=build_s,
            n_vectors=n,
            stats=stats,
        )
    )
    print(f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms", flush=True)
    del idx
    gc.collect()

    # IVF-RaBitQ-1b + Rerank(f16)
    for k_cand in k_cands:
        print(f"kANNolo IVF-RaBitQ-1b + Rerank(f16) k_cand={k_cand} …", flush=True)
        path = cache_dir / f"kannolo_ivf_rabitq1b_rerank_f16_k{k_cand}.kannolo"
        t0 = time.perf_counter()
        idx = try_load(path)
        if idx is None:
            idx = kannolo.build(
                xb_host,
                metric="ip",
                encoder=kannolo.RaBitQ(bits=1),
                index=kannolo.IVF(n_lists=nlist, spherical=True),
                rerank=kannolo.Rerank(kannolo.Plain("f16")),
            )
            idx.save(str(path))
            build_s = time.perf_counter() - t0
        else:
            build_s = float("nan")
        disk_mb = path.stat().st_size / (1024 * 1024)
        ram_mb = max(idx.nbytes / (1024 * 1024), disk_mb)

        def make_s(index, kc):
            def _s(q, k):
                _d, ids = index.search(q, k=k, nprobe=nprobe, k_candidates=kc)
                return ids

            return _s

        stats = measure_search(make_s(idx, k_cand), xq, neighbors, topk)
        rows.append(
            row(
                "kANNolo",
                f"IVF-RaBitQ-1b + Rerank(f16) (k={k_cand}, nprobe={nprobe})",
                ram_mb=ram_mb,
                disk_mb=disk_mb,
                build_s=build_s,
                n_vectors=n,
                stats=stats,
                extra={"k_cand": k_cand},
            )
        )
        print(
            f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms",
            flush=True,
        )
        del idx
        gc.collect()

    if not skip_hnsw:
        for k_cand in k_cands:
            print(f"kANNolo HNSW-RaBitQ-1b + Rerank(f16) k_cand={k_cand} …", flush=True)
            path = cache_dir / f"kannolo_hnsw_rabitq1b_rerank_f16_k{k_cand}.kannolo"
            t0 = time.perf_counter()
            idx = try_load(path)
            if idx is None:
                idx = kannolo.build(
                    xb_host,
                    metric="ip",
                    encoder=kannolo.RaBitQ(bits=1),
                    index=kannolo.HNSW(m=32, ef_construction=200),
                    rerank=kannolo.Rerank(kannolo.Plain("f16")),
                )
                idx.save(str(path))
                build_s = time.perf_counter() - t0
            else:
                build_s = float("nan")
            disk_mb = path.stat().st_size / (1024 * 1024)
            ram_mb = max(idx.nbytes / (1024 * 1024), disk_mb)

            def make_s(index, kc):
                def _s(q, k):
                    _d, ids = index.search(q, k=k, k_candidates=kc)
                    return ids

                return _s

            stats = measure_search(make_s(idx, k_cand), xq, neighbors, topk)
            rows.append(
                row(
                    "kANNolo",
                    f"HNSW-RaBitQ-1b + Rerank(f16) (k={k_cand}, M=32)",
                    ram_mb=ram_mb,
                    disk_mb=disk_mb,
                    build_s=build_s,
                    n_vectors=n,
                    stats=stats,
                    extra={"k_cand": k_cand},
                )
            )
            print(
                f"  R@10={stats['r_at_10']:.4f} mean={stats['latency_mean_ms']:.3f} ms",
                flush=True,
            )
            del idx
            gc.collect()

    del xb_host
    gc.collect()
    return rows


# ---------------------------------------------------------------------------
# mrl-index (via release CLI)
# ---------------------------------------------------------------------------


def run_mrl_cells(
    *,
    repo: Path,
    data: Path,
    ivf_dir: Path,
    stage2_dir: Path,
    n_queries: int,
    shortlist: int,
    nlist: int,
    nprobes: list[int],
    out_dir: Path,
    mrl_bin: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    def invoke(label: str, nprobe: int, stage2: bool, io_mode: str | None) -> dict[str, Any]:
        # Recompute per cell so Stage-2 encode finishing mid-run is reflected.
        disk_mb_1st = dir_size_bytes(ivf_dir) / (1024 * 1024)
        disk_mb_s2 = (
            dir_size_bytes(stage2_dir) / (1024 * 1024) if stage2_dir.exists() else disk_mb_1st
        )
        json_out = out_dir / f"{label}.json"
        cmd = [
            str(mrl_bin),
            "bench-retrieval",
            "--label",
            label,
            "--data",
            str(data),
            "--queries",
            str(n_queries),
            "--shortlist",
            str(shortlist),
            "--ivf-nlist",
            str(nlist),
            "--ivf-nprobe",
            str(nprobe),
            "--ivf-index-dir",
            str(ivf_dir if not stage2 else stage2_dir),
            "--out",
            str(json_out),
        ]
        if stage2:
            # mrl-default funnel=256 (benchmarking/default_profile.json)
            cmd += [
                "--stage2-rerank",
                "--stage2-top-k",
                "256",
                "--stage2-bits",
                "4",
                "--stage2-path",
                str(stage2_dir / "stage2.bin"),
                "--stage2-io-mode",
                io_mode or "mmap_prefault",
            ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["RAYON_NUM_THREADS"] = "1"
        print(" ", " ".join(cmd), flush=True)
        # Peak RSS of child via /usr/bin/time -f if available; else approximate.
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"mrl-index failed ({proc.returncode}): {label}")
        sys.stderr.write(proc.stderr)
        print(proc.stdout, flush=True)
        report = json.loads(json_out.read_text())
        mean_total = (
            float(report.get("mean_plan_ms") or 0.0)
            + float(report.get("mean_centroid_ms") or 0.0)
            + float(report.get("mean_scan_ms") or 0.0)
            + float(report.get("mean_stage2_ms") or 0.0)
            + float(report.get("mean_exact_rerank_ms") or 0.0)
        )
        # encode_ms==0 when loading cache; build time unknown → nan (index pre-built).
        encode_ms = float(report.get("encode_ms") or 0.0)
        build_s = encode_ms / 1000.0 if encode_ms > 0 else float("nan")
        disk = disk_mb_s2 if stage2 else disk_mb_1st
        # Approximate RAM as on-disk resident working set for mmap indexes.
        ram = disk
        cfg = (
            f"PaxBlock64 + Residual4Bit (np{nprobe}, sl{shortlist}→128, {io_mode})"
            if stage2
            else f"PaxBlock64 (1st-stage, np{nprobe}, sl{shortlist})"
        )
        stats = {
            "n_queries": report["n_queries"],
            "r_at_10": report["reranked_recall_at_10"],
            "r_at_100": report["reranked_recall_at_100"],
            "latency_mean_ms": mean_total,
            "latency_p50_ms": None,
            "latency_p99_ms": None,
            "qps": 1000.0 / mean_total if mean_total > 0 else 0.0,
            "mean_scan_ms": report.get("mean_scan_ms"),
            "mean_stage2_ms": report.get("mean_stage2_ms"),
            "mean_exact_rerank_ms": report.get("mean_exact_rerank_ms"),
            "wall_s": wall,
            "mrl_json": str(json_out),
        }
        return row(
            "mrl-index",
            cfg,
            ram_mb=ram,
            disk_mb=disk,
            build_s=build_s,
            n_vectors=int(report["n_vectors"]),
            stats=stats,
            extra={
                "shortlist_coverage_at_10": report.get("shortlist_coverage_at_10"),
                "stage2_bytes_per_vec": report.get("stage2_bytes_per_vec"),
            },
        )

    for nprobe in nprobes:
        label = f"mrl_pax_np{nprobe}_sl{shortlist}"
        print(f"mrl-index 1st-stage nprobe={nprobe} …", flush=True)
        rows.append(invoke(label, nprobe, stage2=False, io_mode=None))

    if (stage2_dir / "stage2.bin").exists():
        for nprobe in nprobes:
            for io_mode in ("mmap_prefault", "parallel_pread"):
                label = f"mrl_res4_np{nprobe}_sl{shortlist}_{io_mode}"
                print(
                    f"mrl-index Residual4Bit nprobe={nprobe} io={io_mode} …",
                    flush=True,
                )
                rows.append(invoke(label, nprobe, stage2=True, io_mode=io_mode))
    else:
        print(
            f"WARN: missing {stage2_dir / 'stage2.bin'}; skipping Stage-2 cells",
            flush=True,
        )
    return rows


def write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    md = path.with_suffix(".md")
    hw = payload.get("hardware", {})
    lines = [
        "# External baselines — MS MARCO Gemma2 1M",
        "",
        f"N={payload.get('n_corpus')} · d={payload.get('dims')} · queries={payload.get('n_queries')} · 1T",
        "",
        f"Hardware: {hw.get('vcpus')} vCPUs · {hw.get('ram_gb')} GiB RAM · "
        f"AVX2={hw.get('avx2')} · {hw.get('cpu_model')}",
        "",
        "| System | Config (`1M, d=768, 1T`) | RAM (MB) | Disk (MB) | Build (s) | R@10 | R@100 | Mean (ms) | QPS (1T) | B/vec RAM | B/vec Disk |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sorted(payload["rows"], key=lambda x: (x["system"], x["config"])):
        def fmt(v, nd=4):
            if v is None:
                return "—"
            try:
                if isinstance(v, float) and (v != v):  # NaN
                    return "—"
                return f"{v:.{nd}f}"
            except Exception:
                return str(v)

        lines.append(
            "| {sys} | {cfg} | {ram} | {disk} | {build} | {r10} | {r100} | {mean} | {qps} | {bpvr} | {bpvd} |".format(
                sys=r["system"],
                cfg=r["config"],
                ram=fmt(r.get("ram_mb"), 1),
                disk=fmt(r.get("disk_mb"), 1),
                build=fmt(r.get("build_s"), 1),
                r10=fmt(r.get("r_at_10"), 4),
                r100=fmt(r.get("r_at_100"), 4),
                mean=fmt(r.get("latency_mean_ms"), 3),
                qps=fmt(r.get("qps"), 1),
                bpvr=fmt(r.get("bytes_per_vec_ram"), 1),
                bpvd=fmt(r.get("bytes_per_vec_disk"), 1),
            )
        )
    md.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}", flush=True)
    print(f"wrote {md}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        type=Path,
        default=Path("bench_data/msmarco-gemma2-1m"),
    )
    ap.add_argument("--out", type=Path, default=Path("bench_results/external_baselines_1m.json"))
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--dims", type=int, default=768)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--nprobe", type=int, default=128)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--shortlist", type=int, default=1024)
    ap.add_argument(
        "--systems",
        default="mrl,faiss,kannolo",
        help="Comma list: mrl,faiss,kannolo",
    )
    ap.add_argument("--cache-dir", type=Path, default=Path("bench_indexes/external_baselines_1m"))
    ap.add_argument("--ivf-dir", type=Path, default=Path("bench_indexes/ivf_768d_emeans"))
    ap.add_argument("--stage2-dir", type=Path, default=Path("bench_indexes/ivf_768d_s2_res4"))
    ap.add_argument("--mrl-bin", type=Path, default=Path("target/release/mrl-index"))
    ap.add_argument("--mrl-nprobes", default="32,64,128")
    ap.add_argument("--k-cands", default="256,1024")
    ap.add_argument("--skip-hnsw", action="store_true")
    ap.add_argument("--skip-refine", action="store_true")
    ap.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge into existing --out JSON rows (by system+config).",
    )
    args = ap.parse_args()

    systems = {s.strip() for s in args.systems.split(",") if s.strip()}
    k_cands = [int(x) for x in args.k_cands.split(",") if x.strip()]
    mrl_nprobes = [int(x) for x in args.mrl_nprobes.split(",") if x.strip()]

    data = args.data
    if not data.exists():
        # Fall back to the prepared local bin suite.
        alt = Path("data/msmarco_gemma2/1m_bin")
        if alt.exists():
            print(f"data {data} missing; using {alt}", flush=True)
            data = alt
        else:
            raise SystemExit(f"missing data dir: {args.data}")

    xq = np.ascontiguousarray(load_f32_matrix(data / "query_embeddings.bin", args.dims, mmap=False))
    nq = min(args.queries, xq.shape[0])
    xq = xq[:nq]
    neighbors = load_neighbors(data / "neighbors.jsonl", nq, k=100)

    # Corpus via mmap for FAISS/kANNolo (materialized per engine).
    xb = load_f32_matrix(data / "embeddings.bin", args.dims, mmap=True)
    n_corpus = xb.shape[0]

    print(
        f"corpus={n_corpus} dims={args.dims} queries={nq} nlist={args.nlist} "
        f"nprobe={args.nprobe} systems={sorted(systems)}",
        flush=True,
    )
    print(f"hardware: {hardware_specs()}", flush=True)

    rows: list[dict[str, Any]] = []
    if args.merge_existing and args.out.exists():
        prev = json.loads(args.out.read_text())
        rows = list(prev.get("rows", []))
        print(f"merged {len(rows)} existing rows from {args.out}", flush=True)

    repo = Path.cwd()

    if "mrl" in systems:
        rows = [r for r in rows if r.get("system") != "mrl-index"]
        rows.extend(
            run_mrl_cells(
                repo=repo,
                data=data,
                ivf_dir=args.ivf_dir,
                stage2_dir=args.stage2_dir,
                n_queries=nq,
                shortlist=args.shortlist,
                nlist=args.nlist,
                nprobes=mrl_nprobes,
                out_dir=args.out.parent / "external_baselines_1m_mrl",
                mrl_bin=args.mrl_bin,
            )
        )
        write_report(
            args.out,
            {
                "dataset": str(data),
                "n_corpus": n_corpus,
                "dims": args.dims,
                "n_queries": nq,
                "protocol": {
                    "threads": 1,
                    "topk": args.topk,
                    "nlist": args.nlist,
                    "nprobe": args.nprobe,
                    "k_cands": k_cands,
                },
                "hardware": hardware_specs(),
                "rows": rows,
            },
        )

    if "faiss" in systems:
        rows = [r for r in rows if r.get("system") != "FAISS"]
        rows.extend(
            run_faiss_cells(
                xb,
                xq,
                neighbors,
                nlist=args.nlist,
                nprobe=args.nprobe,
                topk=args.topk,
                cache_dir=args.cache_dir,
                skip_hnsw=args.skip_hnsw,
                skip_refine=args.skip_refine,
                k_cands=k_cands,
            )
        )
        write_report(
            args.out,
            {
                "dataset": str(data),
                "n_corpus": n_corpus,
                "dims": args.dims,
                "n_queries": nq,
                "protocol": {
                    "threads": 1,
                    "topk": args.topk,
                    "nlist": args.nlist,
                    "nprobe": args.nprobe,
                    "k_cands": k_cands,
                },
                "hardware": hardware_specs(),
                "rows": rows,
            },
        )

    if "kannolo" in systems:
        rows = [r for r in rows if r.get("system") != "kANNolo"]
        rows.extend(
            run_kannolo_cells(
                xb,
                xq,
                neighbors,
                nlist=args.nlist,
                nprobe=args.nprobe,
                topk=args.topk,
                cache_dir=args.cache_dir,
                k_cands=k_cands,
                skip_hnsw=args.skip_hnsw,
            )
        )

    payload = {
        "dataset": str(data),
        "n_corpus": n_corpus,
        "dims": args.dims,
        "n_queries": nq,
        "protocol": {
            "threads": 1,
            "topk": args.topk,
            "nlist": args.nlist,
            "nprobe": args.nprobe,
            "k_cands": k_cands,
            "mrl_nprobes": mrl_nprobes,
            "shortlist": args.shortlist,
        },
        "hardware": hardware_specs(),
        "rows": rows,
    }
    write_report(args.out, payload)


if __name__ == "__main__":
    main()
