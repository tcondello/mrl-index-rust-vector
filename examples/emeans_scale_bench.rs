//! Scale throughput check for mandatory MRL e-means builder (nlist=16384).
use memmap2::Mmap;
use mrl_index::ivf::{fit_emeans_assign, IvfIndex, ASSIGN_BATCH, MRL_CENTROID_DIMS};
use std::fs::File;
use std::path::Path;
use std::time::Instant;

// Re-export helper via a local copy of assign_all — use public fit + assign batch.
use mrl_index::ivf::assign_centroids_mrl_batch;

fn main() {
    let path = Path::new("data/msmarco_gemma2/1m_bin/embeddings.bin");
    let mmap = unsafe { Mmap::map(&File::open(path).unwrap()).unwrap() };
    let n_full = 1_000_000usize;
    let dims = 768usize;
    assert_eq!(mmap.len(), n_full * dims * 4);
    let rows = |i: usize| -> &[f32] {
        let off = i * dims * 4;
        bytemuck::cast_slice(&mmap[off..off + dims * 4])
    };

    let nlist = 16_384usize;
    let n_pass1 = 200_000usize;
    eprintln!("=== Pass-1 e-means: {n_pass1} × {nlist} (768-d) ===");
    let t0 = Instant::now();
    let fit = fit_emeans_assign(|i| rows(i), n_pass1, nlist, dims, 3, 42);
    let pass1 = t0.elapsed().as_secs_f64();
    println!(
        "PASS1_SECS={pass1:.3}  (internal pass1_secs={:.3})",
        fit.pass1_secs
    );

    eprintln!("=== Pass-2 assign: {n_full} × {nlist} ===");
    let t1 = Instant::now();
    let mut assigned = 0usize;
    let batch = ASSIGN_BATCH;
    let mut i = 0usize;
    while i < n_full {
        let bsz = (n_full - i).min(batch * 16); // larger outer chunk
                                                // process in ASSIGN_BATCH via public API in parallel chunks
        let chunk = bsz;
        let mut batch_full = vec![0.0f32; chunk * dims];
        for j in 0..chunk {
            batch_full[j * dims..(j + 1) * dims].copy_from_slice(&rows(i + j)[..dims]);
        }
        // sub-batch
        for sub in batch_full.chunks(ASSIGN_BATCH * dims) {
            let b = sub.len() / dims;
            let _ =
                assign_centroids_mrl_batch(sub, b, dims, &fit.centroids, &fit.centroids_mrl, nlist);
            assigned += b;
        }
        i += chunk;
        if i.is_multiple_of(200_000) || i >= n_full {
            let elapsed = t1.elapsed().as_secs_f64().max(1e-9);
            eprintln!(
                "  assigned {assigned}/{n_full}  {:.0} vecs/s",
                assigned as f64 / elapsed
            );
        }
    }
    let pass2 = t1.elapsed().as_secs_f64().max(1e-9);
    let vps = n_full as f64 / pass2;
    println!("PASS2_SECS={pass2:.3}  PASS2_VECS_PER_SEC={vps:.1}");

    eprintln!("=== Query centroid routing: nlist={nlist} nprobe=64 ===");
    let ivf = IvfIndex {
        nlist,
        cluster_dims: dims,
        centroids: fit.centroids.clone(),
        centroids_mrl: fit.centroids_mrl.clone(),
        cluster_ranges: (0..nlist as u32).map(|c| (c, c + 1)).collect(),
        row_perm: vec![0u32; nlist],
        cluster_radius: vec![0.0; nlist],
        pass1_secs: fit.pass1_secs,
        active_per_block: 64.0,
    };
    // warm
    let q = rows(0);
    for _ in 0..20 {
        let _ = ivf.select_clusters_timed(q, 64);
    }
    let mut sum = 0.0;
    let nq = 200usize;
    for qi in 0..nq {
        let (_, ms) = ivf.select_clusters_timed(rows(qi % n_pass1), 64);
        sum += ms;
    }
    let mean_ms = sum / nq as f64;
    println!("QUERY_CENTROID_MS={mean_ms:.4}");
    println!(
        "SUMMARY pass1_min={:.2} pass2_vps={:.0} query_ms={:.4} mrl_dims={}",
        pass1 / 60.0,
        vps,
        mean_ms,
        MRL_CENTROID_DIMS
    );
}
