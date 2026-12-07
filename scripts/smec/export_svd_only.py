#!/usr/bin/env python3
"""Export plain covariance-SVD orthogonal rotation Q_init (0 epochs of SMRL/QAT) for Ablation A."""
import json
from pathlib import Path
import numpy as np

from train_smec_adaptor import DIMS, band_energy_stats


def project_f32(arr: np.ndarray, q_mat: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    n = arr.shape[0]
    out = np.empty((n, DIMS), dtype=np.float32)
    qt = np.ascontiguousarray(q_mat.T, dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        z = np.ascontiguousarray(arr[start:end], dtype=np.float32) @ qt
        z /= np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-12)
        out[start:end] = z
    return out


def main():
    ms_dir = Path("data/msmarco_gemma2/1m_bin")
    out_root = Path("bench_data/smec_eval")

    ms_corpus = np.memmap(ms_dir / "embeddings.bin", dtype=np.float32, mode="r").reshape(1_000_000, DIMS)
    ms_queries_all = np.memmap(ms_dir / "query_embeddings.bin", dtype=np.float32, mode="r").reshape(-1, DIMS)
    ms_eval_queries = np.ascontiguousarray(ms_queries_all[:1000])
    ms_train_queries = np.ascontiguousarray(ms_queries_all[1000:])

    # Exact same seed=42 and train split as train_smec_adaptor.py
    rng = np.random.default_rng(42)
    train_corpus_idx = rng.choice(1_000_000, size=600_000, replace=False)
    train_corpus_idx.sort()
    x_train = np.concatenate([np.ascontiguousarray(ms_corpus[train_corpus_idx]), ms_train_queries], axis=0)
    svd_sub = x_train[rng.choice(x_train.shape[0], size=100_000, replace=False)]
    cov_u = svd_sub - svd_sub.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(cov_u, full_matrices=False)
    q_init = np.ascontiguousarray(vt, dtype=np.float32)

    ms_svd_c = project_f32(ms_corpus, q_init)
    ms_svd_q = project_f32(ms_eval_queries, q_init)
    ms_svd_dir = out_root / "msmarco_1m_svd"
    ms_svd_dir.mkdir(parents=True, exist_ok=True)
    ms_svd_c.tofile(ms_svd_dir / "embeddings.bin")
    ms_svd_q.tofile(ms_svd_dir / "query_embeddings.bin")

    wiki_raw_c = np.memmap(out_root / "wiki_200k_raw/embeddings.bin", dtype=np.float32, mode="r").reshape(-1, DIMS)
    wiki_raw_q = np.memmap(out_root / "wiki_200k_raw/query_embeddings.bin", dtype=np.float32, mode="r").reshape(-1, DIMS)
    wiki_svd_c = project_f32(wiki_raw_c, q_init)
    wiki_svd_q = project_f32(wiki_raw_q, q_init)
    wiki_svd_dir = out_root / "wiki_200k_svd"
    wiki_svd_dir.mkdir(parents=True, exist_ok=True)
    wiki_svd_c.tofile(wiki_svd_dir / "embeddings.bin")
    wiki_svd_q.tofile(wiki_svd_dir / "query_embeddings.bin")

    stats = {
        "msmarco_1m_svd": band_energy_stats(ms_svd_c),
        "wiki_200k_svd": band_energy_stats(wiki_svd_c),
    }
    (out_root / "svd_only_energy.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
