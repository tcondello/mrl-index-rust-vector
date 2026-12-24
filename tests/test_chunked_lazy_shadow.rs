use std::collections::HashSet;
use std::io::Write;
use std::sync::Arc;
use std::thread;

use mrl_index::block::source;
use mrl_index::builder::{BuildFromFilesOpts, IndexBuilder, StreamDtype};
use mrl_index::db::{ConcurrentMrlDatabase, MrlDatabase, SearchOpts};

fn synth_unit_vecs(n: usize, dims: usize, seed_offset: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * dims);
    for r in 0..n {
        let row_id = (r + seed_offset + 1) as u64;
        let mut row: Vec<f32> = (0..dims)
            .map(|c| {
                let mut h = row_id
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((c as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
                h ^= h >> 31;
                ((h & 0xFFFF) as f32 / 32767.5) - 1.0
            })
            .collect();
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in &mut row {
            *x /= norm;
        }
        out.extend_from_slice(&row);
    }
    out
}

#[test]
fn chunked_build_from_slice_matches_streaming_build_from_files() {
    let dir_slice = tempfile::tempdir().unwrap();
    let dir_file = tempfile::tempdir().unwrap();
    let n = 160usize;
    let dims = 256usize;
    let vecs = synth_unit_vecs(n, dims, 0);

    // Write raw f32 binary file for build_from_files.
    let bin_path = dir_file.path().join("corpus.f32bin");
    {
        let mut f = std::fs::File::create(&bin_path).unwrap();
        for &x in &vecs {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
        f.sync_all().unwrap();
    }

    let built_slice =
        IndexBuilder::build_from_slice(dir_slice.path(), &vecs, n, dims, None, Some(16)).unwrap();
    let built_file = IndexBuilder::build_from_files(
        dir_file.path().join("idx"),
        &bin_path,
        dims,
        StreamDtype::F32,
        BuildFromFilesOpts {
            nlist: Some(16),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(built_slice.live.live_count(), n);
    assert_eq!(built_file.live.live_count(), n);
    assert_eq!(built_slice.live.ivf.nlist, built_file.live.ivf.nlist);

    // Both indexes should return bit-identical top-10 results for sample queries.
    for qi in [0usize, 17, 73, 145] {
        let q = &vecs[qi * dims..(qi + 1) * dims];
        let a = built_slice
            .live
            .query_vector_scored(q, 16, 256, 10)
            .unwrap();
        let b = built_file.live.query_vector_scored(q, 16, 256, 10).unwrap();
        assert_eq!(a.hits[0].0, qi, "slice self-match failed for q={qi}");
        assert_eq!(b.hits[0].0, qi, "file self-match failed for q={qi}");
        assert_eq!(a.hits.len(), b.hits.len());
        for (ha, hb) in a.hits.iter().zip(&b.hits) {
            assert_eq!(ha.0, hb.0, "id mismatch for q={qi}");
            assert_eq!(ha.1.to_bits(), hb.1.to_bits(), "score mismatch for q={qi}");
        }
    }
}

#[test]
fn lazy_reverse_id_map_stays_none_on_pure_search_and_handles_deletes_compact_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let n = 128usize;
    let dims = 256usize;
    let vecs = synth_unit_vecs(n, dims, 11);

    let db = MrlDatabase::build_from_slice(dir.path(), &vecs, n, dims, None, Some(16)).unwrap();
    drop(db);

    // Open for pure search: reverse ID map MUST stay None (0 B read-only Query RAM).
    let mut db = MrlDatabase::open(dir.path()).unwrap();
    assert!(!db.live().has_reverse_id_map());
    let res = db
        .search(
            &vecs[5 * dims..6 * dims],
            SearchOpts {
                k: 5,
                nprobe: 16,
                shortlist: 256,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(res.hits[0].id, 5);
    assert!(
        !db.live().has_reverse_id_map(),
        "read-only search must not initialize lazy reverse ID map"
    );

    // First delete initializes the reverse ID map and removes the row in O(1).
    assert!(db.delete(5).unwrap());
    assert!(db.live().has_reverse_id_map());
    assert!(
        !db.delete(5).unwrap(),
        "second delete of same id must return false"
    );
    assert!(db.delete(42).unwrap());
    assert!(!db.delete(99_999).unwrap());

    // Deleted rows are immediately excluded from search.
    let res2 = db
        .search(
            &vecs[5 * dims..6 * dims],
            SearchOpts {
                k: 10,
                nprobe: 16,
                shortlist: 256,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(res2.hits.iter().all(|h| h.id != 5 && h.id != 42));

    // Add a live row + compact: compaction repacks row_perm and invalidates reverse map.
    let extra = synth_unit_vecs(1, dims, 500);
    let new_id = db.add(&extra, None, 100, source::DOC).unwrap();
    assert_eq!(new_id, n as u64);
    db.compact().unwrap();
    assert!(
        !db.live().has_reverse_id_map(),
        "compaction must invalidate lazy reverse ID map"
    );
    drop(db);

    // Reopen: deletions persisted, new row present, reverse map starts None.
    let db2 = MrlDatabase::open(dir.path()).unwrap();
    assert!(!db2.live().has_reverse_id_map());
    assert_eq!(db2.len(), n - 2 + 1);
    let res3 = db2
        .search(
            &extra,
            SearchOpts {
                k: 5,
                nprobe: 16,
                shortlist: 256,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(res3.hits[0].id, new_id);
}

#[test]
fn concurrent_shadow_compaction_preserves_all_inserts_with_zero_duplicates() {
    let dir = tempfile::tempdir().unwrap();
    let n_init = 128usize;
    let dims = 256usize;
    let init_vecs = synth_unit_vecs(n_init, dims, 0);

    let db = MrlDatabase::build_from_slice(dir.path(), &init_vecs, n_init, dims, None, Some(16))
        .unwrap();
    // Small compact_threshold so background shadow compaction triggers repeatedly under load.
    let cdb = Arc::new(ConcurrentMrlDatabase::new(db, 16));

    let extra_vecs = Arc::new(synth_unit_vecs(96, dims, 1000));
    let mut handles = Vec::new();

    // 2 concurrent reader threads hammering search during shadow compactions.
    for tid in 0..2usize {
        let cdb_r = Arc::clone(&cdb);
        let init_q = init_vecs[tid * dims..(tid + 1) * dims].to_vec();
        handles.push(thread::spawn(move || {
            for _ in 0..40 {
                let res = cdb_r
                    .search(
                        &init_q,
                        SearchOpts {
                            k: 10,
                            nprobe: 16,
                            shortlist: 256,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let mut seen = HashSet::new();
                for h in &res.hits {
                    assert!(
                        seen.insert(h.id),
                        "duplicate corpus id {} observed during shadow compaction",
                        h.id
                    );
                }
            }
        }));
    }

    // 2 concurrent writer threads inserting 48 vectors each (96 total) while compaction runs.
    let mut inserted_ids_handles = Vec::new();
    for wid in 0..2usize {
        let cdb_w = Arc::clone(&cdb);
        let vecs_w = Arc::clone(&extra_vecs);
        inserted_ids_handles.push(thread::spawn(move || {
            let mut my_ids = Vec::new();
            for i in 0..48usize {
                let idx = wid * 48 + i;
                let v = &vecs_w[idx * dims..(idx + 1) * dims];
                let id = cdb_w.add(v, None, (idx + 1) as u32, source::DOC).unwrap();
                my_ids.push((id, idx));
            }
            my_ids
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    let mut all_inserted = Vec::new();
    for h in inserted_ids_handles {
        all_inserted.extend(h.join().unwrap());
    }

    // Trigger one final compaction and wait for background worker to finish.
    cdb.trigger_compact();
    let compactions = cdb.wait_for_compaction().unwrap();
    assert!(compactions >= 1, "expected at least one shadow compaction");
    assert_eq!(cdb.len(), n_init + 96);

    // Every single inserted vector must be findable with zero duplicates.
    let mut unique_ids = HashSet::new();
    for &(id, idx) in &all_inserted {
        assert!(unique_ids.insert(id), "duplicate assigned id {id}");
        let q = &extra_vecs[idx * dims..(idx + 1) * dims];
        let res = cdb
            .search(
                q,
                SearchOpts {
                    k: 5,
                    nprobe: 16,
                    shortlist: 256,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            res.hits[0].id, id,
            "inserted vector id={id} (idx={idx}) not ranked #1 after shadow compaction"
        );
    }

    // Verify clean reopen from disk has all rows intact.
    drop(cdb);
    let reopened = MrlDatabase::open(dir.path()).unwrap();
    assert_eq!(reopened.len(), n_init + 96);
}
