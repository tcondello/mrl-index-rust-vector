//! Selectivity sweep benchmark for exact single-stage Roaring-bitmap metadata filtering
//! vs naive post-filtering and unfiltered baseline (`--n`, `--dims`, `--queries`).

use std::collections::HashSet;
use std::time::Instant;

use mrl_index::db::{MrlDatabase, SearchOpts};
use mrl_index::metadata::{FilterExpr, MetadataDoc, MetadataValue};
use mrl_index::scan::BlockFilter;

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

fn main() {
    let mut n = 100_000usize;
    let mut dims = 768usize;
    let mut nq = 50usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--n" => n = args.next().expect("--n value").parse().unwrap(),
            "--dims" => dims = args.next().expect("--dims value").parse().unwrap(),
            "--queries" => nq = args.next().expect("--queries value").parse().unwrap(),
            other => panic!("unknown arg: {other}"),
        }
    }

    let vecs = synth_unit_vecs(n, dims, 0);
    let queries = synth_unit_vecs(nq, dims, 10_000_000);
    let docs: Vec<MetadataDoc> = (0..n)
        .map(|i| {
            let mut d = MetadataDoc::new();
            d.insert("sel_permille".into(), MetadataValue::Int((i % 1000) as i64));
            d
        })
        .collect();

    let dir = tempfile::tempdir().expect("tempdir");
    let t_build = Instant::now();
    let db = MrlDatabase::build_from_slice_with_metadata(
        dir.path(),
        &vecs,
        n,
        dims,
        None,
        Some(&docs),
        None,
    )
    .expect("build filtered index");
    println!(
        "Built N={n} D={dims} in {:.2}s (nlist={})",
        t_build.elapsed().as_secs_f64(),
        db.live().ivf.nlist
    );

    // Unfiltered baseline
    let t_unfilt = Instant::now();
    for qi in 0..nq {
        let q = &queries[qi * dims..(qi + 1) * dims];
        let _ = db
            .search(
                q,
                SearchOpts {
                    k: 10,
                    nprobe: 64,
                    shortlist: 1024,
                    filter: BlockFilter::default(),
                    metadata_filter: None,
                },
            )
            .unwrap();
    }
    let unfilt_ms = t_unfilt.elapsed().as_secs_f64() * 1000.0 / nq as f64;
    println!("Unfiltered baseline: {unfilt_ms:.3} ms/q");

    println!(
        "{:<10} {:>12} {:>12} {:>12} {:>12}",
        "Selectiv", "Bitmap ms/q", "Bitmap R@10", "PostFlt ms/q", "PostFlt R@10"
    );
    for (label, max_permille) in [
        ("0.1%", 0i64),
        ("1%", 9),
        ("5%", 49),
        ("10%", 99),
        ("50%", 499),
        ("100%", 999),
    ] {
        let expr = FilterExpr::range("sel_permille", Some(0), Some(max_permille));
        let mut bm_ms = 0.0;
        let mut pf_ms = 0.0;
        let mut bm_r10 = 0.0;
        let mut pf_r10 = 0.0;

        for qi in 0..nq {
            let q = &queries[qi * dims..(qi + 1) * dims];
            // Exact filtered top-10 GT
            let mut gt: Vec<(usize, f32)> = (0..n)
                .filter(|&i| (i % 1000) as i64 <= max_permille)
                .map(|i| {
                    let sc: f32 = q
                        .iter()
                        .zip(&vecs[i * dims..(i + 1) * dims])
                        .map(|(a, b)| a * b)
                        .sum();
                    (i, sc)
                })
                .collect();
            gt.sort_by(|a, b| b.1.total_cmp(&a.1));
            let gt_set: HashSet<u64> = gt.iter().take(10).map(|&(id, _)| id as u64).collect();

            let t0 = Instant::now();
            let res_bm = db
                .search(
                    q,
                    SearchOpts {
                        k: 10,
                        nprobe: 64,
                        shortlist: 1024,
                        filter: BlockFilter::default(),
                        metadata_filter: Some(expr.clone()),
                    },
                )
                .unwrap();
            bm_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let hit_bm = res_bm
                .hits
                .iter()
                .filter(|h| gt_set.contains(&h.id))
                .count();
            bm_r10 += hit_bm as f64 / gt_set.len().max(1) as f64;

            // Naive post-filtering: fetch unfiltered top-256 and filter afterward
            let t1 = Instant::now();
            let res_pf = db
                .search(
                    q,
                    SearchOpts {
                        k: 256,
                        nprobe: 64,
                        shortlist: 1024,
                        filter: BlockFilter::default(),
                        metadata_filter: None,
                    },
                )
                .unwrap();
            let kept: Vec<u64> = res_pf
                .hits
                .iter()
                .map(|h| h.id)
                .filter(|&id| (id as usize % 1000) as i64 <= max_permille)
                .take(10)
                .collect();
            pf_ms += t1.elapsed().as_secs_f64() * 1000.0;
            let hit_pf = kept.iter().filter(|id| gt_set.contains(id)).count();
            pf_r10 += hit_pf as f64 / gt_set.len().max(1) as f64;
        }

        println!(
            "{:<10} {:>12.3} {:>12.4} {:>12.3} {:>12.4}",
            label,
            bm_ms / nq as f64,
            bm_r10 / nq as f64,
            pf_ms / nq as f64,
            pf_r10 / nq as f64
        );
    }
}
