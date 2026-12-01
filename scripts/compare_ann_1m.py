#!/usr/bin/env python3
"""Head-to-head ANN compare on MS MARCO Gemma2 1M embeddings.

Competitors (Python): FAISS IVFFlat, FAISS IVFPQ, FAISS HNSW, USearch HNSW.
Protocol matches our retrieval_bench neighbor files (inner product on L2-normalized
vectors ⇒ cosine).

MRL production funnel timings/recall are expected from
`mrl-index bench-retrieval` (passed in via --mrl-json) so both sides share the
same queries / ground truth.

Example:
  python3 scripts/compare_ann_1m.py \\
    --data data/msmarco_gemma2/1m_bin \\
    --out reports/compare_ann_1m.json \\
    --queries 1000 --nlist 1024 --nprobe 128
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def load_f32_matrix(path: Path, dims: int) -> np.ndarray:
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


def recall_at(truth: list[int], pred: list[int], k: int) -> float:
    if not truth:
        return 1.0
    t = set(truth[:k])
    if not t:
        return 1.0
    hit = sum(1 for p in pred[:k] if p in t)
    return hit / min(len(t), k)


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = int(round(p * (len(s) - 1)))
    return s[min(idx, len(s) - 1)]


def measure_search(
    search_fn,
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
        pred = ids[0].tolist() if hasattr(ids[0], "tolist") else list(ids[0])
        r10 += recall_at(neighbors[i], pred, 10)
        r100 += recall_at(neighbors[i], pred, 100)
    inv = float(nq)
    return {
        "n_queries": nq,
        "r_at_10": r10 / inv,
        "r_at_100": r100 / inv,
        "latency_mean_ms": sum(times_ms) / inv,
        "latency_p50_ms": percentile(times_ms, 0.50),
        "latency_p99_ms": percentile(times_ms, 0.99),
        "qps": 1000.0 / (sum(times_ms) / inv),
    }


def index_nbytes(path: Path | None, fallback: int) -> int:
    if path is not None and path.exists():
        return path.stat().st_size
    return fallback


def build_faiss_ivfflat(xb: np.ndarray, nlist: int, seed: int = 42):
    import faiss

    d = xb.shape[1]
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.perf_counter()
    index.train(xb)
    index.add(xb)
    build_s = time.perf_counter() - t0
    return index, build_s


def build_faiss_ivfpq(xb: np.ndarray, nlist: int, m: int = 96, nbits: int = 8):
    import faiss

    d = xb.shape[1]
    assert d % m == 0, f"dims {d} must be divisible by PQ m={m}"
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
    faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.perf_counter()
    index.train(xb)
    index.add(xb)
    build_s = time.perf_counter() - t0
    return index, build_s


def build_faiss_hnsw(xb: np.ndarray, m: int = 32, ef_construction: int = 200):
    import faiss

    d = xb.shape[1]
    index = faiss.IndexHNSWFlat(d, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    faiss.omp_set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.perf_counter()
    index.add(xb)
    build_s = time.perf_counter() - t0
    return index, build_s


def build_usearch_hnsw(xb: np.ndarray, connectivity: int = 16):
    from usearch.index import Index

    d = xb.shape[1]
    index = Index(ndim=d, metric="ip", dtype="f32", connectivity=connectivity)
    t0 = time.perf_counter()
    index.add(np.arange(xb.shape[0], dtype=np.int64), xb)
    build_s = time.perf_counter() - t0
    return index, build_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/msmarco_gemma2/1m_bin"))
    ap.add_argument("--out", type=Path, default=Path("reports/compare_ann_1m.json"))
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--dims", type=int, default=768)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--nprobe", type=int, default=128)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--hnsw-ef", type=int, default=64)
    ap.add_argument("--skip-hnsw", action="store_true", help="Skip FAISS HNSW (slow build)")
    ap.add_argument("--skip-usearch", action="store_true")
    ap.add_argument("--skip-ivfpq", action="store_true")
    ap.add_argument("--mrl-json", type=Path, default=None, help="Optional MRL bench JSON to merge")
    ap.add_argument("--cache-dir", type=Path, default=Path("bench_indexes/compare_ann_1m"))
    args = ap.parse_args()

    data = args.data
    xb = load_f32_matrix(data / "embeddings.bin", args.dims)
    xq = load_f32_matrix(data / "query_embeddings.bin", args.dims)
    nq = min(args.queries, xq.shape[0])
    xq = xq[:nq]
    neighbors = load_neighbors(data / "neighbors.jsonl", nq, k=100)
    assert len(neighbors) == nq

    print(
        f"corpus={xb.shape[0]} dims={xb.shape[1]} queries={nq} "
        f"nlist={args.nlist} nprobe={args.nprobe}",
        flush=True,
    )

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # --- FAISS IVFFlat ---
    print("building FAISS IVFFlat …", flush=True)
    ivf, ivf_build = build_faiss_ivfflat(xb, args.nlist)
    ivf.nprobe = args.nprobe
    ivf_path = args.cache_dir / "faiss_ivfflat.faiss"
    import faiss

    faiss.write_index(ivf, str(ivf_path))

    def search_ivf(q, k):
        _d, ids = ivf.search(q, k)
        return ids

    stats = measure_search(search_ivf, xq, neighbors, args.topk)
    rows.append(
        {
            "system": "FAISS IVFFlat",
            "config": f"nlist={args.nlist}, nprobe={args.nprobe}, metric=IP",
            "build_s": ivf_build,
            "index_mb": index_nbytes(ivf_path, xb.nbytes + args.nlist * args.dims * 4)
            / (1024 * 1024),
            "bytes_per_vec_est": (xb.nbytes + args.nlist * args.dims * 4) / xb.shape[0],
            **stats,
        }
    )
    print(
        f"  IVFFlat R@10={stats['r_at_10']:.4f} mean_ms={stats['latency_mean_ms']:.3f}",
        flush=True,
    )

    # --- FAISS IVFPQ ---
    if not args.skip_ivfpq:
        print("building FAISS IVFPQ (m=96, 8-bit) …", flush=True)
        ivfpq, ivfpq_build = build_faiss_ivfpq(xb, args.nlist, m=96, nbits=8)
        ivfpq.nprobe = args.nprobe
        pq_path = args.cache_dir / "faiss_ivfpq.faiss"
        faiss.write_index(ivfpq, str(pq_path))

        def search_pq(q, k):
            _d, ids = ivfpq.search(q, k)
            return ids

        stats = measure_search(search_pq, xq, neighbors, args.topk)
        # PQ codes ≈ nlist centroids + n * (m bytes) + coarse
        est = args.nlist * args.dims * 4 + xb.shape[0] * 96
        rows.append(
            {
                "system": "FAISS IVFPQ",
                "config": f"nlist={args.nlist}, nprobe={args.nprobe}, m=96, nbits=8, metric=IP",
                "build_s": ivfpq_build,
                "index_mb": index_nbytes(pq_path, est) / (1024 * 1024),
                "bytes_per_vec_est": est / xb.shape[0],
                **stats,
            }
        )
        print(
            f"  IVFPQ R@10={stats['r_at_10']:.4f} mean_ms={stats['latency_mean_ms']:.3f}",
            flush=True,
        )

    # --- FAISS HNSW ---
    if not args.skip_hnsw:
        print("building FAISS HNSWFlat (M=32) …", flush=True)
        hnsw, hnsw_build = build_faiss_hnsw(xb, m=32, ef_construction=200)
        hnsw.hnsw.efSearch = args.hnsw_ef
        hnsw_path = args.cache_dir / "faiss_hnsw.faiss"
        faiss.write_index(hnsw, str(hnsw_path))

        def search_hnsw(q, k):
            _d, ids = hnsw.search(q, k)
            return ids

        stats = measure_search(search_hnsw, xq, neighbors, args.topk)
        rows.append(
            {
                "system": "FAISS HNSWFlat",
                "config": f"M=32, efSearch={args.hnsw_ef}, metric=IP",
                "build_s": hnsw_build,
                "index_mb": index_nbytes(hnsw_path, xb.nbytes * 2) / (1024 * 1024),
                "bytes_per_vec_est": (2.0 * xb.nbytes) / xb.shape[0],
                **stats,
            }
        )
        print(
            f"  HNSW R@10={stats['r_at_10']:.4f} mean_ms={stats['latency_mean_ms']:.3f}",
            flush=True,
        )

    # --- USearch HNSW ---
    if not args.skip_usearch:
        print("building USearch HNSW (connectivity=16) …", flush=True)
        uidx, ubuild = build_usearch_hnsw(xb, connectivity=16)

        def search_usearch(q, k):
            matches = uidx.search(q, k)
            # usearch returns BatchMatches / Matches; normalize to (1, k) ids
            keys = np.asarray(matches.keys)
            if keys.ndim == 1:
                keys = keys.reshape(1, -1)
            return keys

        stats = measure_search(search_usearch, xq, neighbors, args.topk)
        # Rough: graph + vectors
        est = int(xb.nbytes * 1.5)
        rows.append(
            {
                "system": "USearch HNSW",
                "config": "connectivity=16, metric=ip, dtype=f32",
                "build_s": ubuild,
                "index_mb": est / (1024 * 1024),
                "bytes_per_vec_est": est / xb.shape[0],
                **stats,
            }
        )
        print(
            f"  USearch R@10={stats['r_at_10']:.4f} mean_ms={stats['latency_mean_ms']:.3f}",
            flush=True,
        )

    if args.mrl_json and args.mrl_json.exists():
        mrl = json.loads(args.mrl_json.read_text())
        rows.append(
            {
                "system": "mrl-index (this work)",
                "config": mrl.get("config_summary", mrl.get("label", "see mrl json")),
                "build_s": mrl.get("build_s"),
                "index_mb": mrl.get("index_mb"),
                "bytes_per_vec_est": mrl.get("bytes_per_vec_est", 64),
                "n_queries": mrl.get("n_queries", nq),
                "r_at_10": mrl.get("r_at_10") or mrl.get("reranked_recall_at_10"),
                "r_at_100": mrl.get("r_at_100") or mrl.get("reranked_recall_at_100"),
                "latency_mean_ms": mrl.get("latency_mean_ms")
                or mrl.get("mean_total_ms")
                or mrl.get("mean_scan_ms"),
                "latency_p50_ms": mrl.get("latency_p50_ms"),
                "latency_p99_ms": mrl.get("latency_p99_ms"),
                "qps": mrl.get("qps"),
                "source": str(args.mrl_json),
            }
        )

    report = {
        "dataset": str(data),
        "n_corpus": int(xb.shape[0]),
        "dims": int(xb.shape[1]),
        "n_queries": nq,
        "protocol": {
            "metric": "inner_product (L2-normalized ⇒ cosine)",
            "topk": args.topk,
            "nlist": args.nlist,
            "nprobe": args.nprobe,
            "hnsw_efSearch": args.hnsw_ef,
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}", flush=True)

    # Markdown table
    md = args.out.with_suffix(".md")
    lines = [
        "# ANN comparison — MS MARCO Gemma2 1M",
        "",
        f"Queries: {nq} · dims={args.dims} · metric=IP",
        "",
        "| System | Config | R@10 | R@100 | mean ms/q | p99 ms/q | Index MB | B/vec (est) | Build s |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            "| {system} | {config} | {r10} | {r100} | {mean} | {p99} | {mb} | {bpv} | {build} |".format(
                system=r["system"],
                config=r.get("config", ""),
                r10=f"{r.get('r_at_10', float('nan')):.4f}"
                if r.get("r_at_10") is not None
                else "—",
                r100=f"{r.get('r_at_100', float('nan')):.4f}"
                if r.get("r_at_100") is not None
                else "—",
                mean=f"{r.get('latency_mean_ms', float('nan')):.3f}"
                if r.get("latency_mean_ms") is not None
                else "—",
                p99=f"{r.get('latency_p99_ms', float('nan')):.3f}"
                if r.get("latency_p99_ms") is not None
                else "—",
                mb=f"{r.get('index_mb', float('nan')):.1f}"
                if r.get("index_mb") is not None
                else "—",
                bpv=f"{r.get('bytes_per_vec_est', float('nan')):.0f}"
                if r.get("bytes_per_vec_est") is not None
                else "—",
                build=f"{r.get('build_s', float('nan')):.1f}"
                if r.get("build_s") is not None
                else "—",
            )
        )
    md.write_text("\n".join(lines) + "\n")
    print(f"wrote {md}", flush=True)


if __name__ == "__main__":
    main()
