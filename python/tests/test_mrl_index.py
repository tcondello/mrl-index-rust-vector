"""End-to-end pytest suite for mrl_index Python bindings."""

from __future__ import annotations

import numpy as np
import pytest

from mrl_index import MrlIndex


def _make_rank_512_vectors(n: int, dims: int = 768, rank: int = 512, seed: int = 42) -> np.ndarray:
    """Generate unit-normalized 768-d vectors lying in a random 512-d subspace."""
    rng = np.random.default_rng(seed)
    # Random orthonormal basis of shape (rank, dims)
    q, _ = np.linalg.qr(rng.standard_normal((dims, rank), dtype=np.float32))
    basis = q.T  # (rank, dims)
    coeffs = rng.standard_normal((n, rank), dtype=np.float32)
    vecs = coeffs @ basis
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return (vecs / np.clip(norms, 1e-8, None)).astype(np.float32)


def test_build_open_search_and_auto_rank_512(tmp_path):
    vecs = _make_rank_512_vectors(n=1024, dims=768, rank=512, seed=7)
    idx_dir = str(tmp_path / "idx_rank512")

    idx = MrlIndex.build(idx_dir, vecs, nlist=16)
    assert idx.len() == 1024
    assert len(idx) == 1024
    assert idx.dims == 768
    assert idx.stage2_dims == 512

    # Reopen from disk cleanly
    reopened = MrlIndex.open(idx_dir)
    assert reopened.len() == 1024
    assert reopened.dims == 768
    assert reopened.stage2_dims == 512

    # 1D single query search — exact self-hit must be rank 0
    ids_1d, scores_1d = reopened.search(vecs[42], k=10, nprobe=16, shortlist=256)
    assert ids_1d.shape == (10,)
    assert scores_1d.shape == (10,)
    assert ids_1d.dtype == np.int64
    assert scores_1d.dtype == np.float32
    assert int(ids_1d[0]) == 42
    assert float(scores_1d[0]) > 0.95

    # 2D batch query search (also works with float16 input)
    q_batch = vecs[[0, 17, 100, 511]].astype(np.float16)
    ids_2d, scores_2d = reopened.search(q_batch, k=5, nprobe=16, shortlist=256)
    assert ids_2d.shape == (4, 5)
    assert scores_2d.shape == (4, 5)
    assert ids_2d[:, 0].tolist() == [0, 17, 100, 511]


def test_live_add_ttfq_and_fsst_text_roundtrip(tmp_path):
    rng = np.random.default_rng(123)
    base = rng.standard_normal((256, 256), dtype=np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    base_texts = [f"Passage #{i}: Matryoshka UTF-8 café 日本語 — payload {i * 7}" for i in range(256)]

    idx_dir = str(tmp_path / "idx_fsst")
    idx = MrlIndex.build(idx_dir, base, texts=base_texts, nlist=16)
    assert idx.len() == 256

    # Verify byte-exact UTF-8 roundtrip via FSST on base search
    ids, scores, texts = idx.search(base[19], k=5, nprobe=16, shortlist=256)
    assert int(ids[0]) == 19
    assert texts[0] == base_texts[19]

    # Live-append new vectors + texts into WAL delta and verify immediate TTFQ visibility
    new_vecs = rng.standard_normal((4, 256), dtype=np.float32)
    new_vecs /= np.linalg.norm(new_vecs, axis=1, keepdims=True)
    new_texts = [
        "Fresh WAL insert 0: immediate TTFQ visibility 🚀",
        "Fresh WAL insert 1: FSST symbol table reuse",
        "Fresh WAL insert 2: zero-copy NumPy",
        "Fresh WAL insert 3: Δ-ring check",
    ]
    assigned = idx.add(new_vecs, texts=new_texts)
    assert assigned == [256, 257, 258, 259]
    assert idx.len() == 260

    ids_new, scores_new, texts_new = idx.search(new_vecs[0], k=5, nprobe=16, shortlist=256)
    assert 256 in ids_new.tolist()
    pos = ids_new.tolist().index(256)
    assert float(scores_new[pos]) > 0.9
    assert texts_new[pos] == new_texts[0]

    # Reopen and confirm WAL + FSST texts persisted across restart
    reopened = MrlIndex.open(idx_dir)
    assert reopened.len() == 260
    ids_r, _, texts_r = reopened.search(new_vecs[2], k=5, nprobe=16, shortlist=256)
    assert 258 in ids_r.tolist()
    assert texts_r[ids_r.tolist().index(258)] == new_texts[2]


def test_small_corpus_bootstrap_build(tmp_path):
    """Corpora with n < 16 must build cleanly in zero-centroid bootstrap mode."""
    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((8, 256), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    texts = [f"tiny doc {i}" for i in range(8)]
    idx_dir = str(tmp_path / "idx_tiny")
    idx = MrlIndex.build(idx_dir, vecs, texts=texts)
    assert len(idx) == 8
    ids, scores, hit_texts = idx.search(vecs[3], k=3)
    assert int(ids[0]) == 3
    assert float(scores[0]) > 0.9
    assert hit_texts[0] == "tiny doc 3"


def test_error_handling_raises_value_error(tmp_path):
    idx_dir = str(tmp_path / "idx_err")

    # Wrong dtype (int32 / float64)
    with pytest.raises(ValueError):
        MrlIndex.build(idx_dir, np.zeros((32, 256), dtype=np.int32))
    with pytest.raises(ValueError):
        MrlIndex.build(idx_dir, np.zeros((32, 256), dtype=np.float64))

    # Non-2D array
    with pytest.raises(ValueError):
        MrlIndex.build(idx_dir, np.zeros((256,), dtype=np.float32))
    with pytest.raises(ValueError):
        MrlIndex.build(idx_dir, np.zeros((2, 16, 256), dtype=np.float32))

    # Dim < 192 (must raise clean ValueError, never panic)
    with pytest.raises(ValueError):
        MrlIndex.build(idx_dir, np.ones((32, 128), dtype=np.float32))

    # Valid build then bad dim / bad dtype on add() and search()
    rng = np.random.default_rng(99)
    vecs = rng.standard_normal((256, 256), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    idx = MrlIndex.build(idx_dir, vecs, nlist=16)

    with pytest.raises(ValueError):
        idx.add(np.ones((2, 128), dtype=np.float32))
    with pytest.raises(ValueError):
        idx.add(np.ones((2, 256), dtype=np.float64))
    with pytest.raises(ValueError):
        idx.search(np.ones((128,), dtype=np.float32), k=5)
    with pytest.raises(ValueError):
        idx.search(np.ones((1, 2, 256), dtype=np.float32), k=5)
    with pytest.raises(ValueError):
        idx.search(np.ones((256,), dtype=np.float32), k=0)


def test_build_from_files_f16_tsv_and_reopen(tmp_path):
    vecs = _make_rank_512_vectors(n=1024, dims=768, rank=512, seed=19)
    vec_path = tmp_path / "docs.f16bin"
    vecs.astype(np.float16).tofile(vec_path)

    tsv_path = tmp_path / "collection.tsv"
    with tsv_path.open("w", encoding="utf-8") as f:
        for i in range(1024):
            f.write(f"{i}\tLoTTE passage {i} with UTF-8 café & π.\n")

    idx_dir = str(tmp_path / "idx_stream_f16")
    idx = MrlIndex.build_from_files(
        idx_dir,
        str(vec_path),
        dims=768,
        dtype="f16",
        texts_path=str(tsv_path),
        nlist=16,
        sample_size=1024,
    )
    assert idx.len() == 1024
    assert idx.dims == 768
    assert idx.stage2_dims == 512

    reopened = MrlIndex.open(idx_dir)
    ids, scores, texts = reopened.search(vecs[77], k=5, nprobe=16, shortlist=256)
    assert int(ids[0]) == 77
    assert float(scores[0]) > 0.95
    assert texts[0] == "LoTTE passage 77 with UTF-8 café & π."


def test_build_from_files_f32_jsonl_and_validation(tmp_path):
    import json

    rng = np.random.default_rng(31)
    vecs = rng.standard_normal((256, 256), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    vec_path = tmp_path / "embeddings.bin"
    vecs.tofile(vec_path)

    jsonl_path = tmp_path / "texts.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for i in range(256):
            f.write(json.dumps({"title": f"Doc {i}", "text": f"Body {i}"}) + "\n")

    idx_dir = str(tmp_path / "idx_stream_jsonl")
    idx = MrlIndex.build_from_files(
        idx_dir,
        str(vec_path),
        dims=256,
        dtype="f32",
        texts_path=str(jsonl_path),
        nlist=16,
    )
    assert len(idx) == 256
    ids, scores, texts = idx.search(vecs[15], k=3, nprobe=16, shortlist=256)
    assert int(ids[0]) == 15
    assert float(scores[0]) > 0.95
    assert texts[0] == "Doc 15 — Body 15"

    # Vector-only streaming build + validation errors
    vec_only_dir = str(tmp_path / "idx_stream_veconly")
    idx_vo = MrlIndex.build_from_files(vec_only_dir, str(vec_path), dims=256, nlist=16)
    ids_vo, _ = idx_vo.search(vecs[15], k=3, nprobe=16, shortlist=256)
    assert int(ids_vo[0]) == 15

    with pytest.raises(ValueError):
        MrlIndex.build_from_files(str(tmp_path / "bad_dtype"), str(vec_path), dims=256, dtype="bf16")
    with pytest.raises(ValueError):
        MrlIndex.build_from_files(str(tmp_path / "bad_dim"), str(vec_path), dims=128)
    with pytest.raises(RuntimeError):
        MrlIndex.build_from_files(str(tmp_path / "bad_size"), str(vec_path), dims=260)


def test_delete_compact_filters_and_explain_search(tmp_path):
    rng = np.random.default_rng(2026)
    base = rng.standard_normal((128, 256), dtype=np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    texts = [f"base doc {i}" for i in range(128)]

    idx_dir = str(tmp_path / "idx_parity")
    idx = MrlIndex.build(idx_dir, base, texts=texts, nlist=16)

    # Add a live vector with custom timestamp & source_mask=4 (CODE)
    live = rng.standard_normal((1, 256), dtype=np.float32)
    live /= np.linalg.norm(live, axis=1, keepdims=True)
    added = idx.add(live, texts=["live code snippet"], timestamp=5000, source_mask=4)
    assert added == [128]
    assert len(idx) == 129

    # Filtered search must return only the CODE hit in [4000, 6000]
    ids_f, _, texts_f = idx.search(
        live[0], k=5, nprobe=16, shortlist=256, time_lo=4000, time_hi=6000, source_mask=4
    )
    assert ids_f.tolist() == [128]
    assert texts_f == ["live code snippet"]

    # explain_search with exact ground truth
    dots = base @ base[5]
    gt = np.argsort(-dots)[:10].tolist()
    diag = idx.explain_search(base[5], k=10, nprobe=16, shortlist=256, ground_truth=gt)
    assert len(diag["probed_clusters"]) == 16
    assert diag["blocks_scanned"] > 0
    assert diag["total_us"] > 0.0
    assert diag["ceiling"]["cluster_cov_at_k"] == pytest.approx(1.0)
    assert diag["ceiling"]["bottleneck"] == "at_ceiling"

    # Soft-delete + compact + reopen
    assert idx.delete(5) is True
    stats = idx.compact()
    assert stats["n_compacted"] == 1
    assert len(idx) == 128

    reopened = MrlIndex.open(idx_dir)
    assert len(reopened) == 128
    ids_after, _, _ = reopened.search(base[5], k=5, nprobe=16, shortlist=256)
    assert 5 not in ids_after.tolist()
