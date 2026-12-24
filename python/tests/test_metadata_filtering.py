import json
import numpy as np
import pytest
import mrl_index


def _unit_vecs(n: int, dims: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dims)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v


def test_python_metadata_filtering_build_add_compact_reopen(tmp_path):
    n, dims = 128, 256
    vecs = _unit_vecs(n, dims, seed=7)
    texts = [f"doc {i}" for i in range(n)]
    meta = [
        {"category": "sci" if i % 4 == 0 else "news", "year": 2020 + (i % 5), "active": i % 2 == 0}
        for i in range(n)
    ]

    idx_dir = str(tmp_path / "meta_idx")
    idx = mrl_index.MrlIndex.build(idx_dir, vecs, texts=texts, nlist=16, metadata=meta)

    # Shorthand equality dict
    ids, scores, out_texts = idx.search(vecs[0], k=10, nprobe=16, filter={"category": "sci"})
    assert ids[0] == 0
    assert all(i % 4 == 0 for i in ids)
    assert out_texts[0] == "doc 0"

    # Compound And + Range + Not dict
    compound = {
        "and": [
            {"eq": ["category", "sci"]},
            {"range": ["year", 2022, 2024]},
            {"not": {"eq": ["active", False]}},
        ]
    }
    ids2, _, _ = idx.search(vecs[8], k=10, nprobe=16, filter=compound)
    assert len(ids2) > 0
    for i in ids2:
        assert i % 4 == 0
        assert 2022 <= 2020 + (i % 5) <= 2024
        assert i % 2 == 0

    # JSON string FilterExpr
    json_filter = json.dumps({"In": {"field": "year", "values": [2024]}})
    ids_json, _, _ = idx.search(vecs[4], k=10, nprobe=16, filter=json_filter)
    assert len(ids_json) > 0
    assert all(2020 + (i % 5) == 2024 for i in ids_json)

    # Live add with new metadata category -> immediately searchable before compaction
    extra = _unit_vecs(2, dims, seed=99)
    new_ids = idx.add(
        extra,
        texts=["vip zero", "vip one"],
        metadata=[{"category": "vip", "year": 2026}, {"category": "vip", "year": 2026}],
    )
    assert new_ids == [n, n + 1]
    ids_vip, _, texts_vip = idx.search(extra[0], k=5, nprobe=16, filter={"category": "vip"})
    assert list(ids_vip[:1]) == [n]
    assert set(ids_vip) == {n, n + 1}
    assert texts_vip[0] == "vip zero"

    # Compact + reopen roundtrip
    idx.compact()
    reopened = mrl_index.MrlIndex.open(idx_dir)
    ids_re, _, texts_re = reopened.search(extra[1], k=5, nprobe=16, filter={"category": "vip"})
    assert ids_re[0] == n + 1
    assert texts_re[0] == "vip one"
