//! Quickstart: build, open, live-add, filter, search, delete, and compact with `MrlDatabase`.

use mrl_index::block::source;
use mrl_index::{BlockFilter, MrlDatabase, SearchOpts};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn make_unit_vecs(n: usize, dims: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * dims];
    for row in out.chunks_exact_mut(dims) {
        let mut n2 = 0.0f32;
        for v in row.iter_mut() {
            let x = rng.gen::<f32>() * 2.0 - 1.0;
            *v = x;
            n2 += x * x;
        }
        let inv = 1.0 / n2.sqrt().max(1e-12);
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let (n, dims) = (256, 256);
    let vecs = make_unit_vecs(n, dims, 42);
    let texts: Vec<String> = (0..n)
        .map(|i| format!("Passage #{i}: local-first Matryoshka retrieval"))
        .collect();

    // 1. Build zero-config index (SVD Q_init + PaxBlock64 v2 + auto-rank Int8 + FSST)
    let mut db = MrlDatabase::build_from_slice(dir.path(), &vecs, n, dims, Some(&texts), Some(16))?;
    println!("Built index: {} live vectors ({}-d)", db.len(), db.dims());

    // 2. Search existing vectors
    let res = db.search(&vecs[17 * dims..18 * dims], SearchOpts::default())?;
    println!(
        "Top hit: id={} score={:.4} text={:?} (scan={:.3}ms stage2={:.3}ms fetch={:.3}ms)",
        res.hits[0].id,
        res.hits[0].score,
        res.hits[0].text,
        res.scan_ms,
        res.stage2_ms,
        res.fetch_ms
    );

    // 3. Live WAL insert with timestamp & source_mask, immediately queryable
    let live_vec = make_unit_vecs(1, dims, 999);
    let new_id = db.add(
        &live_vec,
        Some("Fresh live code snippet"),
        5000,
        source::CODE,
    )?;
    let filtered = db.search(
        &live_vec,
        SearchOpts {
            k: 3,
            nprobe: 16,
            shortlist: 256,
            filter: BlockFilter {
                time_lo: Some(4000),
                time_hi: Some(6000),
                source_mask: Some(source::CODE),
            },
            metadata_filter: None,
        },
    )?;
    println!(
        "Filtered live hit: id={} text={:?}",
        filtered.hits[0].id, filtered.hits[0].text
    );

    // 4. Delete + compact
    db.delete(17)?;
    let stats = db.compact()?;
    println!(
        "Compacted {} delta rows in {:.3}s; live count = {}",
        stats.n_compacted,
        stats.secs,
        db.len()
    );
    let _ = new_id;
    Ok(())
}
