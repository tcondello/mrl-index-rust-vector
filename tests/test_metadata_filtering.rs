use std::collections::HashSet;

use mrl_index::block::source;
use mrl_index::db::{MrlDatabase, SearchOpts};
use mrl_index::metadata::{FilterExpr, MetadataDoc, MetadataValue};
use mrl_index::scan::{set_force_scalar_prefix_scan, BlockFilter};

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
fn metadata_filtering_exact_compliance_and_all_three_regimes() {
    let dir = tempfile::tempdir().unwrap();
    let n = 1024usize;
    let dims = 256usize;
    let vecs = synth_unit_vecs(n, dims, 0);

    // Assign bucketed selectivity attributes so we exercise:
    //   0%, ~0.1% (1/1024), ~1% (10/1024), ~10% (102/1024), ~50% (512/1024), 100%
    // across Regime A (<= shortlist), Regime B (matching_blocks <= nprobe_blocks),
    // and Regime C (matching_blocks > nprobe_blocks).
    let mut docs = Vec::with_capacity(n);
    for i in 0..n {
        let mut d = MetadataDoc::new();
        d.insert("id_mod_1000".into(), MetadataValue::Int((i % 1000) as i64));
        d.insert("id_mod_100".into(), MetadataValue::Int((i % 100) as i64));
        d.insert("id_mod_10".into(), MetadataValue::Int((i % 10) as i64));
        d.insert("half".into(), MetadataValue::Bool(i % 2 == 0));
        d.insert("year".into(), MetadataValue::Int(2000 + (i as i64 % 25)));
        d.insert(
            "tag".into(),
            MetadataValue::Str(
                match i % 4 {
                    0 => "alpha",
                    1 => "beta",
                    2 => "gamma",
                    _ => "delta",
                }
                .into(),
            ),
        );
        docs.push(d);
    }

    let db = MrlDatabase::build_from_slice_with_metadata(
        dir.path(),
        &vecs,
        n,
        dims,
        None,
        Some(&docs),
        Some(16),
    )
    .unwrap();
    assert!(db.live().ivf_meta.is_some());

    let q = &vecs[100 * dims..101 * dims];
    type FilterCase = (&'static str, FilterExpr, Box<dyn Fn(usize) -> bool>);
    let cases: Vec<FilterCase> = vec![
        (
            "0% empty",
            FilterExpr::eq("tag", "nonexistent"),
            Box::new(|_| false),
        ),
        (
            "0.1% Regime A (1/1024)",
            FilterExpr::eq("id_mod_1000", 100i64),
            Box::new(|i| i % 1000 == 100),
        ),
        (
            "1% Regime A (In)",
            FilterExpr::is_in("id_mod_100", vec![MetadataValue::Int(0)]),
            Box::new(|i| i % 100 == 0),
        ),
        (
            "10% Regime B/C (Eq)",
            FilterExpr::eq("id_mod_10", 0i64),
            Box::new(|i| i % 10 == 0),
        ),
        (
            "50% Regime C (Bool + Not)",
            FilterExpr::not(FilterExpr::eq("half", false)),
            Box::new(|i| i % 2 == 0),
        ),
        (
            "Compound And+Or+Range",
            FilterExpr::and(vec![
                FilterExpr::or(vec![
                    FilterExpr::eq("tag", "alpha"),
                    FilterExpr::eq("tag", "gamma"),
                ]),
                FilterExpr::range("year", Some(2010), Some(2015)),
            ]),
            Box::new(|i| {
                let t = i % 4;
                let y = 2000 + (i % 25);
                (t == 0 || t == 2) && (2010..=2015).contains(&y)
            }),
        ),
        (
            "100% full",
            FilterExpr::range("year", Some(1999), Some(2030)),
            Box::new(|_| true),
        ),
    ];

    for (label, expr, pred) in cases {
        let expected_set: HashSet<usize> = (0..n).filter(|&i| pred(i)).collect();
        let res = db
            .search(
                q,
                SearchOpts {
                    k: 10,
                    nprobe: 16,
                    shortlist: 256,
                    filter: BlockFilter::default(),
                    metadata_filter: Some(expr),
                },
            )
            .unwrap();

        if expected_set.is_empty() {
            assert!(res.hits.is_empty(), "{label}: expected 0 hits");
            continue;
        }
        assert!(
            !res.hits.is_empty(),
            "{label}: expected non-empty hits (universe={})",
            expected_set.len()
        );
        for h in &res.hits {
            assert!(
                expected_set.contains(&(h.id as usize)),
                "{label}: returned non-matching id {}",
                h.id
            );
        }
        // When the query row itself satisfies the filter, it must rank #1.
        if expected_set.contains(&100) {
            assert_eq!(res.hits[0].id, 100, "{label}: self-match must rank #1");
        }
    }
}

#[test]
fn metadata_live_delta_tombstones_compact_and_reopen_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let n = 128usize;
    let dims = 256usize;
    let vecs = synth_unit_vecs(n, dims, 7);
    let mut docs = Vec::with_capacity(n);
    for i in 0..n {
        let mut d = MetadataDoc::new();
        d.insert("tenant".into(), MetadataValue::Str(format!("t{}", i % 4)));
        d.insert("score_tier".into(), MetadataValue::Int((i % 5) as i64));
        docs.push(d);
    }

    let mut db = MrlDatabase::build_from_slice_with_metadata(
        dir.path(),
        &vecs,
        n,
        dims,
        None,
        Some(&docs),
        Some(16),
    )
    .unwrap();

    // Live-add 4 new vectors with a brand-new tenant "vip" (uncompacted in DeltaBuffer).
    let extra = synth_unit_vecs(4, dims, 5000);
    let mut vip_ids = Vec::new();
    for i in 0..4usize {
        let mut d = MetadataDoc::new();
        d.insert("tenant".into(), MetadataValue::Str("vip".into()));
        d.insert("score_tier".into(), MetadataValue::Int(99));
        let id = db
            .add_with_metadata(
                &extra[i * dims..(i + 1) * dims],
                None,
                100,
                source::DOC,
                Some(&d),
            )
            .unwrap();
        vip_ids.push(id);
    }

    // Query immediately before compaction: must find all 4 VIP rows in DeltaBuffer.
    let vip_filter = FilterExpr::eq("tenant", "vip");
    let res_pre = db
        .search(
            &extra[0..dims],
            SearchOpts {
                k: 10,
                nprobe: 16,
                shortlist: 256,
                filter: BlockFilter::default(),
                metadata_filter: Some(vip_filter.clone()),
            },
        )
        .unwrap();
    assert_eq!(res_pre.hits.len(), 4);
    assert_eq!(res_pre.hits[0].id, vip_ids[0]);

    // Tombstone one VIP row in delta and one base row in main IVF.
    assert!(db.delete(vip_ids[1]).unwrap());
    assert!(db.delete(0).unwrap());

    // Compact delta -> remaps physical-slot metadata.bin atomically.
    db.compact().unwrap();
    drop(db);

    // Reopen from disk and verify both VIP and base filters are exact.
    let db2 = MrlDatabase::open(dir.path()).unwrap();
    assert!(db2.live().ivf_meta.is_some());
    let res_post = db2
        .search(
            &extra[0..dims],
            SearchOpts {
                k: 10,
                nprobe: 16,
                shortlist: 256,
                filter: BlockFilter::default(),
                metadata_filter: Some(vip_filter),
            },
        )
        .unwrap();
    assert_eq!(res_post.hits.len(), 3);
    assert_eq!(res_post.hits[0].id, vip_ids[0]);
    assert!(res_post.hits.iter().all(|h| h.id != vip_ids[1]));

    let res_t0 = db2
        .search(
            &vecs[0..dims],
            SearchOpts {
                k: 10,
                nprobe: 16,
                shortlist: 256,
                filter: BlockFilter::default(),
                metadata_filter: Some(FilterExpr::eq("tenant", "t0")),
            },
        )
        .unwrap();
    assert!(res_t0.hits.iter().all(|h| h.id != 0 && h.id % 4 == 0));
}

#[test]
fn metadata_simd_vs_scalar_bit_identical_and_zero_overhead_when_absent() {
    let dir_plain = tempfile::tempdir().unwrap();
    let dir_meta = tempfile::tempdir().unwrap();
    let n = 256usize;
    let dims = 256usize;
    let vecs = synth_unit_vecs(n, dims, 33);

    // Without metadata, `metadata.bin` is not created and `ivf_meta` stays `None` (0 B RAM).
    let plain =
        MrlDatabase::build_from_slice(dir_plain.path(), &vecs, n, dims, None, Some(16)).unwrap();
    assert!(!dir_plain.path().join("metadata.bin").exists());
    assert!(plain.live().ivf_meta.is_none());
    assert!(plain.live().delta_meta.is_none());

    // With metadata, SIMD and scalar Stage-1 masked scans produce identical results.
    let docs: Vec<MetadataDoc> = (0..n)
        .map(|i| {
            let mut d = MetadataDoc::new();
            d.insert("bucket".into(), MetadataValue::Int((i % 3) as i64));
            d
        })
        .collect();
    let db = MrlDatabase::build_from_slice_with_metadata(
        dir_meta.path(),
        &vecs,
        n,
        dims,
        None,
        Some(&docs),
        Some(16),
    )
    .unwrap();

    let q = &vecs[12 * dims..13 * dims];
    let opts = SearchOpts {
        k: 10,
        nprobe: 8,
        shortlist: 64,
        filter: BlockFilter::default(),
        metadata_filter: Some(FilterExpr::eq("bucket", 0i64)),
    };

    set_force_scalar_prefix_scan(false);
    let r_simd = db.search(q, opts.clone()).unwrap();
    set_force_scalar_prefix_scan(true);
    let r_scalar = db.search(q, opts).unwrap();
    set_force_scalar_prefix_scan(false);

    assert_eq!(r_simd.hits.len(), r_scalar.hits.len());
    for (a, b) in r_simd.hits.iter().zip(&r_scalar.hits) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
    }
}
