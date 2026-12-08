//! Step C Micro-Test: 4 KiB Page-Aligned `512 B/vec` + Separate Scales (`0.00%` split-page reads)
//! vs `516 B/vec` packed `stage2.bin` (`12.64%` split-page reads) under `io_uring` Cold & Warm cache.

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("stage2_aligned_microbench requires Linux (io_uring).");
}

#[cfg(target_os = "linux")]
fn main() {
    linux_bench::run();
}

#[cfg(target_os = "linux")]
mod linux_bench {
    use std::collections::HashSet;
    use std::fs::{self, File};
    use std::io::{BufReader, BufWriter, Read, Write};
    use std::os::unix::fs::FileExt;
    use std::os::unix::io::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use clap::Parser;
    use half::f16;
    use mrl_index::config::{EngineConfig, Stage2IoMode};
    use mrl_index::eden::EdenFit;
    use mrl_index::ivf::scan_ivf_blocks_with_clusters;
    use mrl_index::live_ivf::LiveIvfIndex;
    use mrl_index::pipeline::QueryPipeline;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use serde::Deserialize;

    const DIMS: usize = 512;
    const WAVE_SIZE: usize = 256;
    const RING_DEPTH: u32 = 512;

    #[derive(Parser, Debug)]
    #[command(name = "stage2_aligned_microbench")]
    struct Args {
        #[arg(long, default_value = "bench_indexes/enwiki_gemma2_mrl")]
        index_dir: PathBuf,
        #[arg(long, default_value_t = 64)]
        nprobe: usize,
        #[arg(long, default_value_t = 1024)]
        shortlist: usize,
        #[arg(long, default_value_t = 1000)]
        num_queries: usize,
        #[arg(long, default_value_t = 100)]
        cold_lat_queries: usize,
        #[arg(long, default_value_t = 100)]
        qps_queries: usize,
    }

    #[derive(Deserialize)]
    struct EvalNeighbor {
        neighbor_row_ids: Vec<usize>,
    }

    struct AlignedStage2 {
        file: File,
        path: PathBuf,
        scales: Vec<[u8; 4]>, // (f16 min, f16 scale) per row — 24.4 MiB for 6.41M rows
        n: usize,
    }

    struct Worker {
        ring: io_uring::IoUring,
        bufs: Vec<u8>,
    }

    thread_local! {
        static WORKER: std::cell::RefCell<Option<Worker>> = const { std::cell::RefCell::new(None) };
    }

    fn with_worker<R>(f: impl FnOnce(&mut Worker) -> std::io::Result<R>) -> std::io::Result<R> {
        WORKER.with(|c| {
            let mut s = c.borrow_mut();
            if s.is_none() {
                *s = Some(Worker {
                    ring: io_uring::IoUring::new(RING_DEPTH)?,
                    bufs: vec![0u8; WAVE_SIZE * DIMS],
                });
            }
            f(s.as_mut().unwrap())
        })
    }

    #[inline]
    fn score_bit8_512(q: &[f32], codes: &[u8], min_scale: [u8; 4]) -> f32 {
        let min_val = f16::from_le_bytes([min_scale[0], min_scale[1]]).to_f32();
        let scale = f16::from_le_bytes([min_scale[2], min_scale[3]]).to_f32();
        let mut dot = 0.0f32;
        let mut q_sum = 0.0f32;
        for i in 0..DIMS {
            let qi = q[i];
            dot += qi * (codes[i] as f32);
            q_sum += qi;
        }
        min_val * q_sum + scale * dot
    }

    impl AlignedStage2 {
        fn build_or_open(index_dir: &Path, n: usize) -> std::io::Result<Self> {
            let codes_path = index_dir.join("stage2_aligned512.bin");
            let scales_path = index_dir.join("stage2_aligned512.scales");
            let expected_codes = (n * DIMS) as u64;
            let expected_scales = (n * 4) as u64;

            let need_build = match (fs::metadata(&codes_path), fs::metadata(&scales_path)) {
                (Ok(mc), Ok(ms)) => mc.len() != expected_codes || ms.len() != expected_scales,
                _ => true,
            };

            if need_build {
                eprintln!("Repacking stage2.bin (516 B/vec) -> stage2_aligned512.bin (512 B/vec, 8/page) + scales...");
                let t0 = Instant::now();
                let mut src =
                    BufReader::with_capacity(8 << 20, File::open(index_dir.join("stage2.bin"))?);
                let mut hdr = [0u8; 64];
                src.read_exact(&mut hdr)?;
                let hdr_dims = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
                let hdr_bpv = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as usize;
                if hdr_dims != 512 || hdr_bpv != 516 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "stage2_aligned_microbench requires 512-d Int8 stage2.bin (516 B/vec), got dims={hdr_dims} bpv={hdr_bpv}"
                        ),
                    ));
                }
                let mut dst_codes = BufWriter::with_capacity(8 << 20, File::create(&codes_path)?);
                let mut dst_scales = BufWriter::with_capacity(4 << 20, File::create(&scales_path)?);
                let mut row = [0u8; 516];
                for _ in 0..n {
                    src.read_exact(&mut row)?;
                    dst_scales.write_all(&row[0..4])?;
                    dst_codes.write_all(&row[4..516])?;
                }
                dst_codes.flush()?;
                dst_scales.flush()?;
                eprintln!("Repacked {n} rows in {:.1}s", t0.elapsed().as_secs_f64());
            }

            let scales_bytes = fs::read(&scales_path)?;
            let scales: Vec<[u8; 4]> = scales_bytes
                .chunks_exact(4)
                .map(|c| [c[0], c[1], c[2], c[3]])
                .collect();
            let file = File::open(&codes_path)?;
            Ok(Self {
                file,
                path: codes_path,
                scales,
                n,
            })
        }

        fn drop_page_cache(&self) -> std::io::Result<()> {
            extern "C" {
                fn posix_fadvise(
                    fd: std::os::raw::c_int,
                    offset: std::os::raw::c_long,
                    len: std::os::raw::c_long,
                    advice: std::os::raw::c_int,
                ) -> std::os::raw::c_int;
            }
            let rc = unsafe { posix_fadvise(self.file.as_raw_fd(), 0, 0, 4) };
            if rc != 0 {
                return Err(std::io::Error::from_raw_os_error(rc));
            }
            Ok(())
        }

        fn score_sorted_iouring(&self, q_rot: &[f32], ids_sorted: &[usize]) -> Vec<(usize, f32)> {
            if ids_sorted.is_empty() {
                return Vec::new();
            }
            let fd = io_uring::types::Fd(self.file.as_raw_fd());
            let mut out = Vec::with_capacity(ids_sorted.len());
            with_worker(|worker| {
                for wave in ids_sorted.chunks(WAVE_SIZE) {
                    let n_wave = wave.len();
                    let base_ptr = worker.bufs.as_mut_ptr();
                    {
                        let mut sq = worker.ring.submission();
                        for (slot, &id) in wave.iter().enumerate() {
                            let ptr = unsafe { base_ptr.add(slot * DIMS) };
                            let off = (id * DIMS) as u64;
                            let sqe = io_uring::opcode::Read::new(fd, ptr, DIMS as u32)
                                .offset(off)
                                .build()
                                .user_data(slot as u64);
                            unsafe {
                                sq.push(&sqe).expect("sq capacity");
                            }
                        }
                    }
                    let mut done = 0usize;
                    while done < n_wave {
                        worker.ring.submit_and_wait(n_wave - done)?;
                        let mut cq = worker.ring.completion();
                        for cqe in &mut cq {
                            let slot = cqe.user_data() as usize;
                            let id = wave[slot];
                            let slice = &mut worker.bufs[slot * DIMS..(slot + 1) * DIMS];
                            if cqe.result() != DIMS as i32 {
                                self.file.read_exact_at(slice, (id * DIMS) as u64)?;
                            }
                            out.push((id, score_bit8_512(q_rot, slice, self.scales[id])));
                            done += 1;
                        }
                    }
                }
                Ok(())
            })
            .expect("iouring aligned read");
            out
        }

        fn submit_wave(&self, ids: &[usize]) -> Vec<usize> {
            let items: Vec<usize> = ids
                .iter()
                .copied()
                .filter(|&id| id < self.n)
                .take(WAVE_SIZE)
                .collect();
            if items.is_empty() {
                return items;
            }
            let fd = io_uring::types::Fd(self.file.as_raw_fd());
            with_worker(|worker| {
                let base_ptr = worker.bufs.as_mut_ptr();
                {
                    let mut sq = worker.ring.submission();
                    for (slot, &id) in items.iter().enumerate() {
                        let ptr = unsafe { base_ptr.add(slot * DIMS) };
                        let off = (id * DIMS) as u64;
                        let sqe = io_uring::opcode::Read::new(fd, ptr, DIMS as u32)
                            .offset(off)
                            .build()
                            .user_data(slot as u64);
                        unsafe {
                            sq.push(&sqe).expect("sq capacity");
                        }
                    }
                }
                worker.ring.submit()?;
                Ok(())
            })
            .expect("iouring submit wave");
            items
        }

        fn finish_wave(&self, q_rot: &[f32], items: &[usize]) -> Vec<(usize, f32)> {
            if items.is_empty() {
                return Vec::new();
            }
            let n_wave = items.len();
            let mut out = Vec::with_capacity(n_wave);
            with_worker(|worker| {
                let mut done = 0usize;
                while done < n_wave {
                    worker.ring.submit_and_wait(n_wave - done)?;
                    let mut cq = worker.ring.completion();
                    for cqe in &mut cq {
                        let slot = cqe.user_data() as usize;
                        let id = items[slot];
                        let slice = &mut worker.bufs[slot * DIMS..(slot + 1) * DIMS];
                        if cqe.result() != DIMS as i32 {
                            self.file.read_exact_at(slice, (id * DIMS) as u64)?;
                        }
                        out.push((id, score_bit8_512(q_rot, slice, self.scales[id])));
                        done += 1;
                    }
                }
                Ok(())
            })
            .expect("iouring finish wave");
            out
        }
    }

    fn read_vm_rss_mib() -> f64 {
        if let Ok(s) = fs::read_to_string("/proc/self/status") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
        0.0
    }

    fn measure_residency_pct(path: &Path) -> f64 {
        use memmap2::MmapOptions;
        let file = File::open(path).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        let mmap = unsafe { MmapOptions::new().map(&file).unwrap() };
        let n_pages = len.div_ceil(4096);
        let mut vec = vec![0u8; n_pages];
        extern "C" {
            fn mincore(
                addr: *mut std::ffi::c_void,
                length: usize,
                vec: *mut u8,
            ) -> std::os::raw::c_int;
        }
        let rc = unsafe {
            mincore(
                mmap.as_ptr() as *mut std::ffi::c_void,
                len,
                vec.as_mut_ptr(),
            )
        };
        drop(mmap);
        if rc != 0 {
            return -1.0;
        }
        100.0 * (vec.iter().filter(|&&b| (b & 1) != 0).count() as f64) / (n_pages as f64)
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn query_aligned(
        live: &LiveIvfIndex,
        s2: &AlignedStage2,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        lookahead: bool,
    ) -> (Vec<usize>, f64) {
        let q_rot = live.rotation.rotate_query(query);
        let mut cfg = live.config.clone();
        cfg.shortlist_cand = shortlist_cand;
        let pipe = QueryPipeline::with_eden(&cfg, &live.eden);
        let plan = pipe.build_plan(&q_rot);
        let (clusters, _) = live.ivf.select_clusters_timed(&q_rot, nprobe);

        if !lookahead {
            let hits =
                scan_ivf_blocks_with_clusters(&live.blocks, &plan, &cfg, &live.ivf, &clusters);
            let mut ids: Vec<usize> = live
                .ivf
                .remap_hits(&hits)
                .into_iter()
                .filter(|&id| id < s2.n)
                .collect();
            let t1 = Instant::now();
            ids.sort_unstable();
            let mut scored = s2.score_sorted_iouring(&q_rot, &ids);
            let k = live.config.stage2_top_k.min(scored.len()).max(1);
            if scored.len() > k {
                scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                scored.truncate(k);
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let s2_ms = t1.elapsed().as_secs_f64() * 1000.0;
            (scored.into_iter().map(|(i, _)| i).collect(), s2_ms)
        } else {
            let wave1_n = (clusters.len() / 3).clamp(1, 24).min(clusters.len());
            let (w1_c, w2_c) = clusters.split_at(wave1_n);
            let w1_hits = scan_ivf_blocks_with_clusters(&live.blocks, &plan, &cfg, &live.ivf, w1_c);
            let mut w1_prefetch: Vec<usize> = live
                .ivf
                .remap_hits(&w1_hits)
                .into_iter()
                .take(256)
                .collect();
            w1_prefetch.sort_unstable();
            w1_prefetch.dedup();
            let inflight = s2.submit_wave(&w1_prefetch);

            let mut merged = w1_hits;
            if !w2_c.is_empty() {
                merged.extend(scan_ivf_blocks_with_clusters(
                    &live.blocks,
                    &plan,
                    &cfg,
                    &live.ivf,
                    w2_c,
                ));
                if merged.len() > shortlist_cand {
                    merged.select_nth_unstable_by(shortlist_cand, |a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| (a.id.block, a.id.slot).cmp(&(b.id.block, b.id.slot)))
                    });
                    merged.truncate(shortlist_cand);
                }
                merged.sort_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then_with(|| (a.id.block, a.id.slot).cmp(&(b.id.block, b.id.slot)))
                });
            }
            let final_ids = live.ivf.remap_hits(&merged);
            let t1 = Instant::now();
            let final_set: HashSet<usize> =
                final_ids.iter().copied().filter(|&id| id < s2.n).collect();
            let mut scored = Vec::with_capacity(final_set.len());
            let mut done_set = HashSet::with_capacity(inflight.len());
            for (id, sc) in s2.finish_wave(&q_rot, &inflight) {
                if final_set.contains(&id) {
                    scored.push((id, sc));
                    done_set.insert(id);
                }
            }
            let mut rem: Vec<usize> = final_ids
                .iter()
                .copied()
                .filter(|&id| id < s2.n && !done_set.contains(&id))
                .collect();
            rem.sort_unstable();
            if !rem.is_empty() {
                scored.extend(s2.score_sorted_iouring(&q_rot, &rem));
            }
            let k = live.config.stage2_top_k.min(scored.len()).max(1);
            if scored.len() > k {
                scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                scored.truncate(k);
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let s2_ms = t1.elapsed().as_secs_f64() * 1000.0;
            (scored.into_iter().map(|(i, _)| i).collect(), s2_ms)
        }
    }

    fn generate_distinct_queries(live: &LiveIvfIndex, num_queries: usize) -> Vec<Vec<f32>> {
        let dims = live.dims;
        let nlist = live.ivf.nlist;
        let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_2026);
        let q_mat = live.rotation.as_slice();
        let mut out = Vec::with_capacity(num_queries);
        for qi in 0..num_queries {
            let cid = (qi * 997) % nlist;
            let c_rot = &live.ivf.centroids[cid * dims..(cid + 1) * dims];
            let mut raw = vec![0.0f32; dims];
            for i in 0..dims {
                let ci = c_rot[i];
                let row = &q_mat[i * dims..(i + 1) * dims];
                for j in 0..dims {
                    raw[j] += row[j] * ci;
                }
            }
            let mut norm2 = 0.0f32;
            for v in raw.iter_mut() {
                let noise: f32 = rng.gen_range(-0.04..0.04);
                *v += noise;
                norm2 += *v * *v;
            }
            let inv = 1.0 / norm2.sqrt().max(1e-12);
            for v in raw.iter_mut() {
                *v *= inv;
            }
            out.push(raw);
        }
        out
    }

    fn run_mode(
        label: &str,
        live: &Arc<LiveIvfIndex>,
        s2: &Arc<AlignedStage2>,
        eval_q: &[Vec<f32>],
        eval_nb: &[Vec<usize>],
        queries: &[Vec<f32>],
        args: &Args,
        lookahead: bool,
    ) {
        let mut r10_sum = 0.0;
        let mut r100_sum = 0.0;
        for (q, nb) in eval_q.iter().zip(eval_nb.iter()) {
            let (ids, _) = query_aligned(live, s2, q, args.nprobe, args.shortlist, lookahead);
            let gt10: HashSet<usize> = nb.iter().take(10).copied().collect();
            let got10: HashSet<usize> = ids.iter().take(10).copied().collect();
            r10_sum += (gt10.intersection(&got10).count() as f64) / 10.0;
            let k100 = nb.len().min(100);
            let gt100: HashSet<usize> = nb.iter().take(k100).copied().collect();
            let got100: HashSet<usize> = ids.iter().take(k100).copied().collect();
            r100_sum += (gt100.intersection(&got100).count() as f64) / (k100 as f64);
        }
        let r10 = r10_sum / eval_q.len() as f64;
        let r100 = r100_sum / eval_q.len() as f64;

        let cold_lat_q = &queries[..args.cold_lat_queries.min(queries.len())];
        let qps_q = &queries[..args.qps_queries.min(queries.len())];

        // COLD
        s2.drop_page_cache().unwrap();
        let res_pct = measure_residency_pct(&s2.path);
        eprintln!("\n=== {label} COLD (mincore={res_pct:.2}%, split-4KiB=0.00%) ===");
        let mut c_s2 = Vec::with_capacity(cold_lat_q.len());
        let mut c_tot = Vec::with_capacity(cold_lat_q.len());
        for q in cold_lat_q {
            let t0 = Instant::now();
            let (_, s2_ms) = query_aligned(live, s2, q, args.nprobe, args.shortlist, lookahead);
            c_s2.push(s2_ms);
            c_tot.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        c_s2.sort_by(|a, b| a.total_cmp(b));
        c_tot.sort_by(|a, b| a.total_cmp(b));

        let run_paced = |qs: &[Vec<f32>], target: f64| -> f64 {
            let interval = Duration::from_secs_f64(1.0 / target);
            let start = Instant::now();
            let mut lats = Vec::with_capacity(qs.len());
            for (i, q) in qs.iter().enumerate() {
                let t = start + interval.mul_f64(i as f64);
                let now = Instant::now();
                if t > now {
                    std::thread::sleep(t - now);
                }
                let t0 = Instant::now();
                let _ = query_aligned(live, s2, q, args.nprobe, args.shortlist, lookahead);
                lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            percentile(&lats, 0.99)
        };

        s2.drop_page_cache().unwrap();
        let c_1qps = run_paced(&queries[..6], 1.0);
        s2.drop_page_cache().unwrap();
        let c_10qps = run_paced(&queries[..25], 10.0);

        let run_sweep = |cold: bool| -> (f64, usize) {
            let mut best = 0.0f64;
            let mut best_c = 1usize;
            for c in [1usize, 2, 4] {
                if cold {
                    s2.drop_page_cache().unwrap();
                }
                let t0 = Instant::now();
                if c == 1 {
                    for q in qps_q {
                        let _ = query_aligned(live, s2, q, args.nprobe, args.shortlist, lookahead);
                    }
                } else {
                    let chunk_sz = qps_q.len().div_ceil(c);
                    std::thread::scope(|sc| {
                        for ch in qps_q.chunks(chunk_sz) {
                            let l = Arc::clone(live);
                            let s = Arc::clone(s2);
                            sc.spawn(move || {
                                for q in ch {
                                    let _ = query_aligned(
                                        &l,
                                        &s,
                                        q,
                                        args.nprobe,
                                        args.shortlist,
                                        lookahead,
                                    );
                                }
                            });
                        }
                    });
                }
                let qps = qps_q.len() as f64 / t0.elapsed().as_secs_f64();
                eprintln!("  [{label} cold={cold} c={c}] {qps:.2} QPS");
                if qps > best {
                    best = qps;
                    best_c = c;
                }
            }
            (best, best_c)
        };

        let (c_max_qps, c_best_c) = run_sweep(true);
        let c_rss = read_vm_rss_mib();

        // WARM
        for q in cold_lat_q {
            let _ = query_aligned(live, s2, q, args.nprobe, args.shortlist, lookahead);
        }
        let mut w_s2 = Vec::with_capacity(cold_lat_q.len());
        let mut w_tot = Vec::with_capacity(cold_lat_q.len());
        for q in cold_lat_q {
            let t0 = Instant::now();
            let (_, s2_ms) = query_aligned(live, s2, q, args.nprobe, args.shortlist, lookahead);
            w_s2.push(s2_ms);
            w_tot.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        w_s2.sort_by(|a, b| a.total_cmp(b));
        w_tot.sort_by(|a, b| a.total_cmp(b));
        let w_1qps = run_paced(&queries[..6], 1.0);
        let w_10qps = run_paced(&queries[..25], 10.0);
        let (w_max_qps, w_best_c) = run_sweep(false);
        let w_rss = read_vm_rss_mib();

        println!(
        "SUMMARY_ROW|{}|Cold|{:.4}|{:.4}|{:.2} / {:.2}|{:.2} / {:.2}|{:.2} ms|{:.2} ms|{:.1} (c={})|{:.0} MiB",
        label, r10, r100, percentile(&c_s2, 0.50), percentile(&c_s2, 0.99), percentile(&c_tot, 0.50), percentile(&c_tot, 0.99), c_1qps, c_10qps, c_max_qps, c_best_c, c_rss
    );
        println!(
        "SUMMARY_ROW|{}|Warm|{:.4}|{:.4}|{:.2} / {:.2}|{:.2} / {:.2}|{:.2} ms|{:.2} ms|{:.1} (c={})|{:.0} MiB",
        label, r10, r100, percentile(&w_s2, 0.50), percentile(&w_s2, 0.99), percentile(&w_tot, 0.50), percentile(&w_tot, 0.99), w_1qps, w_10qps, w_max_qps, w_best_c, w_rss
    );
    }

    pub fn run() {
        let args = Args::parse();
        let cfg_bytes =
            fs::read_to_string(args.index_dir.join("config.json")).expect("config.json");
        let mut cfg: EngineConfig = serde_json::from_str(&cfg_bytes).expect("parse config.json");
        cfg.stage2_rerank = false; // AlignedStage2 handles Stage-2 directly
        cfg.stage2_io_mode = Stage2IoMode::ParallelPread;
        let eden =
            EdenFit::load_json(args.index_dir.join("eden_prefix.json")).expect("eden_prefix");
        let live =
            Arc::new(LiveIvfIndex::open(&args.index_dir, cfg, eden).expect("open LiveIvfIndex"));
        let n = live.live_count();
        let s2 = Arc::new(AlignedStage2::build_or_open(&args.index_dir, n).expect("AlignedStage2"));

        let eval_dir = args.index_dir.join("eval");
        let raw = fs::read(eval_dir.join("query_embeddings.bin")).unwrap();
        let floats: &[f32] = bytemuck::cast_slice(&raw);
        let nq = floats.len() / live.dims;
        let eval_q: Vec<Vec<f32>> = (0..nq)
            .map(|i| floats[i * live.dims..(i + 1) * live.dims].to_vec())
            .collect();
        let eval_nb: Vec<Vec<usize>> = fs::read_to_string(eval_dir.join("neighbors.jsonl"))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                serde_json::from_str::<EvalNeighbor>(l)
                    .unwrap()
                    .neighbor_row_ids
            })
            .collect();

        let queries = generate_distinct_queries(&live, args.num_queries);
        run_mode(
            "iouring+aligned512",
            &live,
            &s2,
            &eval_q,
            &eval_nb,
            &queries,
            &args,
            false,
        );
        run_mode(
            "lookahead+aligned512",
            &live,
            &s2,
            &eval_q,
            &eval_nb,
            &queries,
            &args,
            true,
        );
    }
}
