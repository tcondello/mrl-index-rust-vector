//! Scale throughput check for mandatory MRL e-means / o-means builder (nlist=16384).
use memmap2::Mmap;
use mrl_index::ivf::{
    assign_centroids_auto_batch, assign_centroids_mrl_batch, fit_emeans_assign,
    fit_emeans_assign_opts, FitEmeansOpts, IvfIndex, ASSIGN_BATCH, MRL_CENTROID_DIMS,
    OMEANS_PROBE_CELLS,
};
use std::fs::File;
use std::path::Path;
use std::time::Instant;

fn wcss_ip(sample: &[f32], n: usize, dims: usize, centroids: &[f32], assigns: &[u16]) -> f64 {
    // For L2-normalized vectors, ‖x−c‖² = 2 − 2⟨x,c⟩ → use sum of (1 − ip) as MSE proxy.
    let mut acc = 0.0f64;
    for i in 0..n {
        let c = assigns[i] as usize;
        let row = &sample[i * dims..(i + 1) * dims];
        let base = c * dims;
        let mut ip = 0.0f32;
        for j in 0..dims {
            ip += row[j] * centroids[base + j];
        }
        acc += (1.0 - ip as f64).max(0.0);
    }
    acc / n as f64
}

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
    eprintln!("=== Pass-1 o-means e-means: {n_pass1} × {nlist} (768-d) ===");
    let t0 = Instant::now();
    let fit = fit_emeans_assign(|i| rows(i), n_pass1, nlist, dims, 3, 42);
    let pass1 = t0.elapsed().as_secs_f64();
    println!(
        "PASS1_SECS={pass1:.3}  (internal pass1_secs={:.3}) omeans_n_coarse={}",
        fit.pass1_secs,
        fit.omeans.as_ref().map(|c| c.n_coarse).unwrap_or(0)
    );

    // WCSS: flat MRL assign vs o-means assign on the same fitted centroids (pass-1 sample).
    eprintln!("=== WCSS gate on pass-1 sample ===");
    let mut sample = vec![0.0f32; n_pass1 * dims];
    for i in 0..n_pass1 {
        sample[i * dims..(i + 1) * dims].copy_from_slice(&rows(i)[..dims]);
    }
    let flat_a = assign_centroids_mrl_batch(
        &sample,
        n_pass1,
        dims,
        &fit.centroids,
        &fit.centroids_mrl,
        nlist,
    );
    let om_a = assign_centroids_auto_batch(
        &sample,
        n_pass1,
        dims,
        &fit.centroids,
        &fit.centroids_mrl,
        nlist,
        fit.omeans.as_ref(),
        OMEANS_PROBE_CELLS,
    );
    let agree = flat_a
        .iter()
        .zip(om_a.iter())
        .filter(|(a, b)| a == b)
        .count() as f64
        / n_pass1 as f64;
    let wcss_flat = wcss_ip(&sample, n_pass1, dims, &fit.centroids, &flat_a);
    let wcss_om = wcss_ip(&sample, n_pass1, dims, &fit.centroids, &om_a);
    let wcss_delta_pct = (wcss_om - wcss_flat) / wcss_flat.max(1e-12) * 100.0;
    println!(
        "WCSS_FLAT={wcss_flat:.6} WCSS_OMEANS={wcss_om:.6} DELTA_PCT={wcss_delta_pct:.3} AGREE={agree:.4}"
    );

    eprintln!("=== Pass-2 o-means assign: {n_full} × {nlist} ===");
    let t1 = Instant::now();
    let mut assigned = 0usize;
    let mut i = 0usize;
    while i < n_full {
        let chunk = (n_full - i).min(ASSIGN_BATCH * 16);
        let mut batch_full = vec![0.0f32; chunk * dims];
        for j in 0..chunk {
            batch_full[j * dims..(j + 1) * dims].copy_from_slice(&rows(i + j)[..dims]);
        }
        for sub in batch_full.chunks(ASSIGN_BATCH * dims) {
            let b = sub.len() / dims;
            let _ = assign_centroids_auto_batch(
                sub,
                b,
                dims,
                &fit.centroids,
                &fit.centroids_mrl,
                nlist,
                fit.omeans.as_ref(),
                OMEANS_PROBE_CELLS,
            );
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

    eprintln!("=== Query centroid routing (o-means): nlist={nlist} nprobe=64 ===");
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
        omeans: fit.omeans.clone(),
    };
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

    // Optional: flat e-means Pass-1 timing reference (forced off) for WCSS of training.
    if std::env::var("OMEANS_FLAT_REF").ok().as_deref() == Some("1") {
        eprintln!("=== Flat e-means reference fit (omeans disabled) ===");
        let flat_fit = fit_emeans_assign_opts(
            |i| rows(i),
            n_pass1,
            nlist,
            dims,
            42,
            FitEmeansOpts {
                epochs: 3,
                omeans_threshold: usize::MAX,
                omeans_probe_cells: OMEANS_PROBE_CELLS,
                omeans_refresh_every: 10,
            },
        );
        println!("FLAT_PASS1_SECS={:.3}", flat_fit.pass1_secs);
        let flat_train_a = assign_centroids_mrl_batch(
            &sample,
            n_pass1,
            dims,
            &flat_fit.centroids,
            &flat_fit.centroids_mrl,
            nlist,
        );
        let wcss_train_flat = wcss_ip(&sample, n_pass1, dims, &flat_fit.centroids, &flat_train_a);
        let wcss_train_om = wcss_ip(&sample, n_pass1, dims, &fit.centroids, &fit.assignments);
        let train_delta = (wcss_train_om - wcss_train_flat) / wcss_train_flat.max(1e-12) * 100.0;
        println!(
            "TRAIN_WCSS_FLAT={wcss_train_flat:.6} TRAIN_WCSS_OMEANS={wcss_train_om:.6} TRAIN_DELTA_PCT={train_delta:.3}"
        );
    }

    let p0_pass1 = 37.6;
    let p0_vps = 32_919.0;
    let speedup_p1 = p0_pass1 / pass1;
    let speedup_p2 = vps / p0_vps;
    println!(
        "SUMMARY pass1_secs={pass1:.3} pass2_vps={vps:.0} query_ms={mean_ms:.4} \
         speedup_p1_vs_p0={speedup_p1:.2}x speedup_p2_vs_p0={speedup_p2:.2}x \
         wcss_delta_pct={wcss_delta_pct:.3} agree={agree:.4} mrl_dims={MRL_CENTROID_DIMS}"
    );
    let pass = speedup_p1 >= 1.5 && speedup_p2 >= 1.5 && wcss_delta_pct <= 1.5;
    println!("MICRO_GATE={}", if pass { "PASS" } else { "FAIL" });
}
