use mrl_index::block::EMBED_DIMS_768;
use mrl_index::config::Stage2IoMode;
use mrl_index::db::{MrlDatabase, SearchOpts};
use mrl_index::stage2::{Stage2Bits, Stage2QuantMode, Stage2Store};
use std::fs::OpenOptions;

fn synth_vecs(n: usize, dims: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f32> = (0..dims)
                .map(|c| (((r * 131 + c * 17 + r * c * 7) % 997) as f32 / 498.5) - 1.0)
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
            v
        })
        .collect()
}

#[test]
fn stage2_coalesced_pread_matches_mmap_bit_exact_across_patterns_and_threads() {
    let dir = tempfile::tempdir().unwrap();
    let n = 400usize;
    let dims = EMBED_DIMS_768;
    let rows = synth_vecs(n, dims);
    let q = &rows[73];

    // Exercise contiguous runs, gap-1, gap-2, wide jumps, duplicates, and >64 KiB spans.
    let mut ids: Vec<usize> = Vec::new();
    ids.extend(0..150); // > 64 KiB contiguous run (150 * 772 = 115,800 B)
    ids.extend([152, 155, 158, 160, 161, 161, 200, 202, 205, 310, 311, 399]);
    let pairs: Vec<(usize, f32)> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 0.01 * (i as f32)))
        .collect();

    for (name, qm, bits) in [
        ("full_bit8", Stage2QuantMode::Full4Bit, Stage2Bits::Bit8),
        ("full_bit4", Stage2QuantMode::Full4Bit, Stage2Bits::Bit4),
        ("res_bit4", Stage2QuantMode::Residual4Bit, Stage2Bits::Bit4),
    ] {
        let path = dir.path().join(format!("{name}.bin"));
        Stage2Store::build_from_f32_with_dims(
            &path,
            |i| rows[i].as_slice(),
            n,
            dims,
            None,
            qm,
            bits,
        )
        .unwrap();

        let s_mmap = Stage2Store::open_with_mode(&path, Stage2IoMode::Mmap, 0).unwrap();
        let s_pread = Stage2Store::open_with_mode(&path, Stage2IoMode::ParallelPread, 0).unwrap();

        let base = s_mmap.rerank_top_k_with_prefix(q, &pairs, 64).unwrap();
        let par = s_pread.rerank_top_k_with_prefix(q, &pairs, 64).unwrap();
        assert_eq!(base.len(), par.len(), "{name} multi-thread len mismatch");
        for (a, b) in base.iter().zip(&par) {
            assert_eq!(a.0, b.0, "{name} multi-thread id mismatch");
            assert_eq!(
                a.1.to_bits(),
                b.1.to_bits(),
                "{name} multi-thread bit mismatch"
            );
        }

        // Also test the explicit 1T sequential fast path via a 1-thread Rayon pool.
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let seq = pool_1t.install(|| s_pread.rerank_top_k_with_prefix(q, &pairs, 64).unwrap());
        assert_eq!(base.len(), seq.len(), "{name} 1T len mismatch");
        for (a, b) in base.iter().zip(&seq) {
            assert_eq!(a.0, b.0, "{name} 1T id mismatch");
            assert_eq!(a.1.to_bits(), b.1.to_bits(), "{name} 1T bit mismatch");
        }
    }
}

#[test]
fn stage2_io_error_propagates_cleanly_through_live_ivf_and_mrl_database() {
    let dir = tempfile::tempdir().unwrap();
    let n = 96usize;
    let dims = EMBED_DIMS_768;
    let rows = synth_vecs(n, dims);
    let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();

    let db = MrlDatabase::build_from_slice(dir.path(), &flat, n, dims, None, Some(16)).unwrap();
    let stage2_path = dir.path().join("stage2.bin");
    assert!(stage2_path.exists());

    // Sanity check before truncation: search succeeds.
    let res = db
        .search(
            &rows[12],
            SearchOpts {
                k: 5,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!res.hits.is_empty());

    // Truncate stage2.bin on disk after open so `read_exact_at` hits UnexpectedEof.
    let f = OpenOptions::new().write(true).open(&stage2_path).unwrap();
    f.set_len(64).unwrap();
    f.sync_all().unwrap();
    drop(f);

    // Must return Err (never panic!) through MrlDatabase::search and LiveIvfIndex.
    let err = db
        .search(
            &rows[12],
            SearchOpts {
                k: 5,
                ..Default::default()
            },
        )
        .expect_err("truncated stage2.bin must propagate IO error through MrlDatabase::search");
    let msg = err.to_string();
    assert!(
        msg.contains("unexpected end of file") || msg.contains("failed to fill whole buffer"),
        "unexpected error message: {msg}"
    );

    // Direct LiveIvfIndex check as well.
    let err2 = db
        .live()
        .query_vector_scored(&rows[12], 16, 256, 5)
        .expect_err("truncated stage2.bin must propagate IO error through LiveIvfIndex");
    assert!(!err2.to_string().is_empty());
}

#[test]
fn live_ivf_query_scratch_reused_cleanly_across_repeated_and_predicate_queries() {
    let dir = tempfile::tempdir().unwrap();
    let n = 128usize;
    let dims = EMBED_DIMS_768;
    let rows = synth_vecs(n, dims);
    let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();

    let db = MrlDatabase::build_from_slice(dir.path(), &flat, n, dims, None, Some(16)).unwrap();
    let live = db.live();

    // Repeated queries reuse thread-local scratch without stale state leakage.
    let first = live.query_vector_scored(&rows[5], 16, 256, 10).unwrap();
    assert_eq!(first.hits[0].0, 5);
    let second = live.query_vector_scored(&rows[77], 16, 256, 10).unwrap();
    assert_eq!(second.hits[0].0, 77);
    let repeat_first = live.query_vector_scored(&rows[5], 16, 256, 10).unwrap();
    assert_eq!(first.hits.len(), repeat_first.hits.len());
    for (a, b) in first.hits.iter().zip(&repeat_first.hits) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.to_bits(), b.1.to_bits());
    }

    // Predicate query also reuses scratch cleanly and filters to even IDs only.
    let even = live
        .query_vector_scored_with_predicate(
            &rows[5],
            16,
            256,
            10,
            mrl_index::BlockFilter::default(),
            Some(|id: usize| id.is_multiple_of(2)),
        )
        .unwrap();
    assert!(!even.hits.is_empty());
    assert!(even.hits.iter().all(|&(id, _)| id.is_multiple_of(2)));
}
