//! Streaming `*_bin/` (`embeddings.bin` + `texts.jsonl`) → `mrl-index` + `FSST` builder.
//!
//! Designed for `./rtx job run` outputs (e.g., ~6.4M English Wikipedia `EmbeddingGemma-2`):
//! - Pass 1 (Zero-OOM): uniformly sample up to 250k vectors from `embeddings.bin` via seek,
//!   fit mandatory covariance SVD (`OrthogonalRotation::fit_svd_from_sample`, auto-rank
//!   `stage2_dims = 512`), `EdenFit`, and `e-means` / `o-means` centroids, plus train the
//!   ~2 KiB FSST symbol table on a text prefix sample.
//! - Pass 2 (Streaming): stream `embeddings.bin` + `texts.jsonl` in 8,192-row batches into
//!   `blocks.bin` (`PaxBlock64` v2), `stage2.bin` (auto-rank `Int8`, `516 B/vec`),
//!   `rotation.f32`, `ivf.json`, `eden_prefix.json`, `config.json`, and `passages/`
//!   (`FSST`-compressed `passages.bin` + `passages.idx`) — compatible out of the box with
//!   Python `MrlIndex.open(out_dir)`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Parser;
use mrl_benchmarks::usearchwiki_e2e::rss_gb;
use mrl_index::block::{PaxBlock64, VECTORS_PER_BLOCK};
use mrl_index::eden::EdenFit;
use mrl_index::encoder::{EdenPrefixEncoder, Encoder};
use mrl_index::ivf::{
    assign_centroids_auto_batch, fit_emeans_assign_opts, save_ivf_index, FitEmeansOpts, IvfIndex,
};
use mrl_index::passage::{FsstPassageWriter, DEFAULT_FSST_SAMPLE_N};
use mrl_index::stage2::{Stage2Bits, Stage2Writer};
use mrl_index::{EngineConfig, OrthogonalRotation, PassageCompression, Stage2IoMode};
use serde::Deserialize;

const DIMS: usize = 768;
const F32_ROW_BYTES: usize = DIMS * 4;
const BATCH_ROWS: usize = 8_192;
const SVD_SAMPLE_CAP: usize = 50_000;
const SEED: u64 = 42;

#[derive(Parser, Debug)]
#[command(name = "build_wiki_index")]
struct Cli {
    /// Input directory containing `embeddings.bin` (`f32[N, 768]`) and `texts.jsonl`.
    #[arg(long)]
    data_dir: PathBuf,

    /// Output `mrl-index` directory (loadable directly via Python `MrlIndex.open(out_dir)`).
    #[arg(long)]
    out_dir: PathBuf,

    /// Target IVF cluster count (default `4096` for ~6.4M; auto-scaled down for small smoke runs).
    #[arg(long, default_value_t = 4096)]
    nlist: usize,

    /// Pass-1 uniform sample size for SVD + EDEN + e-means training (default `250000`).
    #[arg(long, default_value_t = 250_000)]
    sample_size: usize,
}

#[derive(Deserialize)]
struct WikiTextRow {
    #[serde(default)]
    title: String,
    #[serde(default)]
    text: String,
}

fn format_passage(line: &str) -> Result<String> {
    let row: WikiTextRow =
        serde_json::from_str(line).with_context(|| "parse texts.jsonl row as JSON")?;
    let title = row.title.trim();
    let text = row.text.trim();
    if title.is_empty() {
        Ok(text.to_string())
    } else if text.is_empty() {
        Ok(title.to_string())
    } else {
        Ok(format!("{title} — {text}"))
    }
}

fn sample_embeddings_f32(
    emb_path: &Path,
    total_rows: usize,
    target_sample: usize,
) -> Result<(Vec<f32>, usize)> {
    let n_sample = target_sample.min(total_rows).max(1);
    let step = (total_rows / n_sample).max(1);
    let mut f = File::open(emb_path)?;
    let mut out = vec![0.0f32; n_sample * DIMS];
    let mut raw_row = [0u8; F32_ROW_BYTES];
    for i in 0..n_sample {
        let row_idx = (i * step).min(total_rows - 1);
        f.seek(SeekFrom::Start((row_idx * F32_ROW_BYTES) as u64))?;
        f.read_exact(&mut raw_row)?;
        let dst = &mut out[i * DIMS..(i + 1) * DIMS];
        for (slot, chunk) in dst.iter_mut().zip(raw_row.chunks_exact(4)) {
            *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
    Ok((out, n_sample))
}

fn sample_texts_for_fsst(texts_path: &Path, max_samples: usize) -> Result<Vec<String>> {
    let reader = BufReader::with_capacity(2 * 1024 * 1024, File::open(texts_path)?);
    let mut samples = Vec::with_capacity(max_samples);
    for line_res in reader.lines() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        samples.push(format_passage(&line)?);
        if samples.len() >= max_samples {
            break;
        }
    }
    if samples.is_empty() {
        bail!("texts.jsonl at {} is empty", texts_path.display());
    }
    Ok(samples)
}

fn resolve_nlist(requested: usize, total_rows: usize) -> usize {
    if requested == 0 {
        return 1;
    }
    if total_rows < requested.saturating_mul(32) {
        let auto = (total_rows as f64).sqrt().round() as usize;
        auto.clamp(16, requested).min(total_rows).max(1)
    } else {
        requested.min(16_384)
    }
}

fn file_mib(path: &Path) -> f64 {
    fs::metadata(path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t_total = Instant::now();

    let emb_path = cli.data_dir.join("embeddings.bin");
    let texts_path = cli.data_dir.join("texts.jsonl");
    let emb_bytes = fs::metadata(&emb_path)
        .with_context(|| format!("missing {}", emb_path.display()))?
        .len() as usize;
    if !emb_bytes.is_multiple_of(F32_ROW_BYTES) {
        bail!("embeddings.bin size ({emb_bytes} B) not divisible by {F32_ROW_BYTES} (768 × f32)");
    }
    let total_rows = emb_bytes / F32_ROW_BYTES;
    if total_rows == 0 {
        bail!("embeddings.bin is empty");
    }
    if !texts_path.is_file() {
        bail!("missing {}", texts_path.display());
    }

    fs::create_dir_all(&cli.out_dir)?;
    let nlist = resolve_nlist(cli.nlist, total_rows);
    let mut peak_rss = rss_gb();

    // --- Pass 1: Zero-OOM Training (SVD + auto-rank stage2_dims + EDEN + e-means + FSST train) ---
    let t_p1 = Instant::now();
    eprintln!(
        "[build_wiki] Pass 1: N={total_rows}, nlist={nlist} (requested {}), sampling up to {} rows...",
        cli.nlist,
        cli.sample_size.min(total_rows)
    );
    let (sample_raw, n_sample) = sample_embeddings_f32(&emb_path, total_rows, cli.sample_size)?;
    peak_rss = peak_rss.max(rss_gb());

    let svd_n = n_sample.min(SVD_SAMPLE_CAP);
    let svd_stride = (n_sample / svd_n).max(1);
    let mut svd_sample = Vec::with_capacity(svd_n * DIMS);
    for i in 0..svd_n {
        let src_i = (i * svd_stride).min(n_sample - 1);
        svd_sample.extend_from_slice(&sample_raw[src_i * DIMS..(src_i + 1) * DIMS]);
    }
    let t_svd = Instant::now();
    let rotation = OrthogonalRotation::fit_svd_from_sample(&svd_sample, svd_n, DIMS)
        .map_err(|e| anyhow::anyhow!(e))?;
    let svd_s = t_svd.elapsed().as_secs_f64();
    drop(svd_sample);

    let cfg = EngineConfig {
        embed_dims: DIMS,
        ivf_nlist: Some(nlist),
        ivf_nprobe: Some(64.min(nlist)),
        stage2_rerank: true,
        stage2_bits: 8,
        stage2_dims: Some(rotation.recommended_stage2_dims()),
        stage2_top_k: 256,
        stage2_io_mode: Stage2IoMode::ParallelPread,
        passage_compression: PassageCompression::Fsst,
        temporal_filter_enable: false,
        ..EngineConfig::default()
    };
    cfg.validate().map_err(|e| anyhow::anyhow!(e))?;
    let auto_stage2_dims = cfg.resolve_stage2_dims(&rotation);
    rotation.save_dir(&cli.out_dir)?;
    eprintln!(
        "[build_wiki] SVD fit {svd_s:.3}s -> auto stage2_dims={auto_stage2_dims} ({} B/vec)",
        auto_stage2_dims + 4
    );

    let sample_rot = rotation.rotate_batch(&sample_raw, n_sample);
    drop(sample_raw);
    peak_rss = peak_rss.max(rss_gb());

    let eden = EdenFit::fit_prefix(
        (0..n_sample).map(|i| &sample_rot[i * DIMS..(i + 1) * DIMS]),
        4,
        cfg.eden_seed,
    );
    eden.save_json(cli.out_dir.join("eden_prefix.json"))?;

    let emeans_opts = FitEmeansOpts::from_engine(&cfg);
    let fit = fit_emeans_assign_opts(
        |i| &sample_rot[i * DIMS..(i + 1) * DIMS],
        n_sample,
        nlist,
        DIMS,
        SEED,
        emeans_opts,
    );
    drop(sample_rot);

    // Train FSST symbol table on text sample.
    let fsst_samples_owned = sample_texts_for_fsst(&texts_path, DEFAULT_FSST_SAMPLE_N)?;
    let fsst_sample_refs: Vec<&[u8]> = fsst_samples_owned.iter().map(|s| s.as_bytes()).collect();
    let passages_dir = cli.out_dir.join("passages");
    let mut fsst_writer = FsstPassageWriter::create(&passages_dir, &fsst_sample_refs)?;
    eprintln!(
        "[build_wiki] FSST trained in {:.2} ms (n_symbols={}, sample={})",
        fsst_writer.train_ms(),
        fsst_writer.n_symbols(),
        fsst_samples_owned.len()
    );
    drop(fsst_samples_owned);

    let pass1_s = t_p1.elapsed().as_secs_f64();
    peak_rss = peak_rss.max(rss_gb());
    eprintln!(
        "[build_wiki] Pass 1 done in {pass1_s:.1}s (uses_omeans={}, peak_rss={peak_rss:.2} GiB)",
        fit.omeans.is_some()
    );

    // --- Pass 2: Streaming Build (`PaxBlock64` v2 + `stage2.bin` + `FSST` passages) ---
    let t_p2 = Instant::now();
    let encoder = EdenPrefixEncoder::new(DIMS, eden);
    let bits = Stage2Bits::from_u8(cfg.stage2_bits).unwrap();
    let s2_path = cli.out_dir.join("stage2.bin");
    let mut s2_writer = Stage2Writer::create(
        &s2_path,
        total_rows,
        auto_stage2_dims,
        cfg.stage2_quant_mode,
        bits,
    )?;
    let stage2_bpv = s2_writer.meta().bytes_per_vec;

    struct Pending {
        ids: Vec<u32>,
        f32s: Vec<f32>,
        max_r2: f32,
    }
    let mut pending: Vec<Option<Pending>> = (0..nlist).map(|_| None).collect();
    let mut cluster_blocks: Vec<Vec<PaxBlock64>> = vec![Vec::new(); nlist];
    let mut cluster_perms: Vec<Vec<[u32; VECTORS_PER_BLOCK]>> = vec![Vec::new(); nlist];
    let mut cluster_radius = vec![0.0f32; nlist];

    let flush_pending = |c: usize,
                         p: &mut Pending,
                         cluster_blocks: &mut [Vec<PaxBlock64>],
                         cluster_perms: &mut [Vec<[u32; VECTORS_PER_BLOCK]>],
                         cluster_radius: &mut [f32]| {
        let n = p.ids.len();
        if n == 0 {
            return;
        }
        let mut refs: Vec<&[f32]> = Vec::with_capacity(n);
        for i in 0..n {
            refs.push(&p.f32s[i * DIMS..(i + 1) * DIMS]);
        }
        let ts = p.ids.clone();
        let src = vec![0u32; n];
        let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
        slot_rows[..n].copy_from_slice(&p.ids);
        let mut block = encoder.encode_block(&refs, &ts, &src);
        block.header.coarse_cluster_id = c as u16;
        let radius = p.max_r2.sqrt();
        block.header.reserved_a[0..4].copy_from_slice(&radius.to_le_bytes());
        block.recompute_crc();
        cluster_blocks[c].push(block);
        cluster_perms[c].push(slot_rows);
        cluster_radius[c] = cluster_radius[c].max(radius);
        p.ids.clear();
        p.f32s.clear();
        p.max_r2 = 0.0;
    };

    let mut emb_reader = BufReader::with_capacity(8 * 1024 * 1024, File::open(&emb_path)?);
    let mut text_reader = BufReader::with_capacity(4 * 1024 * 1024, File::open(&texts_path)?);
    let mut raw_buf = vec![0u8; BATCH_ROWS * F32_ROW_BYTES];
    let mut f32_buf = vec![0.0f32; BATCH_ROWS * DIMS];
    let mut rot_buf = vec![0.0f32; BATCH_ROWS * DIMS];
    let mut line_buf = String::new();
    let mut done = 0usize;
    let progress_step = (total_rows / 20).max(BATCH_ROWS);
    let mut next_log = progress_step;

    while done < total_rows {
        let take = (total_rows - done).min(BATCH_ROWS);
        emb_reader.read_exact(&mut raw_buf[..take * F32_ROW_BYTES])?;
        for (slot, chunk) in f32_buf[..take * DIMS]
            .iter_mut()
            .zip(raw_buf[..take * F32_ROW_BYTES].chunks_exact(4))
        {
            *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        rotation.rotate_batch_into(&f32_buf[..take * DIMS], take, &mut rot_buf[..take * DIMS]);

        // 1. Stream auto-rank Int8 Stage-2 codes directly to disk.
        s2_writer.write_batch(&rot_buf[..take * DIMS], take, DIMS)?;

        // 2. Assign rotated rows to centroids and pack PaxBlock64 v2 blocks per cluster.
        let assigns = assign_centroids_auto_batch(
            &rot_buf[..take * DIMS],
            take,
            DIMS,
            &fit.centroids,
            &fit.centroids_mrl,
            nlist,
            fit.omeans.as_ref(),
            cfg.omeans_probe_cells.max(1),
        );
        for (r, &c_u16) in assigns.iter().enumerate() {
            let c = c_u16 as usize;
            let row = &rot_buf[r * DIMS..(r + 1) * DIMS];
            let cbase = c * DIMS;
            let mut r2 = 0.0f32;
            for (v, &cval) in row.iter().zip(&fit.centroids[cbase..cbase + DIMS]) {
                let diff = v - cval;
                r2 += diff * diff;
            }
            if pending[c].is_none() {
                pending[c] = Some(Pending {
                    ids: Vec::with_capacity(VECTORS_PER_BLOCK),
                    f32s: Vec::with_capacity(VECTORS_PER_BLOCK * DIMS),
                    max_r2: 0.0,
                });
            }
            let p = pending[c].as_mut().unwrap();
            p.ids.push((done + r) as u32);
            p.f32s.extend_from_slice(row);
            p.max_r2 = p.max_r2.max(r2);
            if p.ids.len() == VECTORS_PER_BLOCK {
                flush_pending(
                    c,
                    p,
                    &mut cluster_blocks,
                    &mut cluster_perms,
                    &mut cluster_radius,
                );
            }

            // 3. Stream matching line from texts.jsonl into FSST passage store.
            loop {
                line_buf.clear();
                let nread = text_reader.read_line(&mut line_buf)?;
                if nread == 0 {
                    bail!(
                        "texts.jsonl ended early at row {} (expected {total_rows} rows)",
                        done + r
                    );
                }
                if !line_buf.trim().is_empty() {
                    break;
                }
            }
            let formatted = format_passage(&line_buf)?;
            fsst_writer.write_text(&formatted)?;
        }

        done += take;
        peak_rss = peak_rss.max(rss_gb());
        if done >= next_log || done == total_rows {
            eprintln!(
                "[build_wiki] Pass 2: {done}/{total_rows} ({:.1}%, {:.1}s, rss={:.2} GiB)",
                100.0 * done as f64 / total_rows as f64,
                t_p2.elapsed().as_secs_f64(),
                rss_gb()
            );
            next_log = done.saturating_add(progress_step);
        }
    }

    for (c, slot) in pending.iter_mut().enumerate() {
        if let Some(p) = slot.as_mut() {
            flush_pending(
                c,
                p,
                &mut cluster_blocks,
                &mut cluster_perms,
                &mut cluster_radius,
            );
        }
    }
    drop(pending);
    s2_writer.finish()?;
    let n_passages = fsst_writer.finish()?;
    if n_passages != total_rows {
        bail!("FSST passages written ({n_passages}) != total_rows ({total_rows})");
    }

    let mut all_blocks = Vec::new();
    let mut row_perm = Vec::new();
    let mut cluster_ranges = Vec::with_capacity(nlist);
    for c in 0..nlist {
        let start = all_blocks.len() as u32;
        all_blocks.append(&mut cluster_blocks[c]);
        for perm in cluster_perms[c].drain(..) {
            row_perm.extend_from_slice(&perm);
        }
        cluster_ranges.push((start, all_blocks.len() as u32));
    }

    let active_per_block = if all_blocks.is_empty() {
        0.0
    } else {
        total_rows as f64 / all_blocks.len() as f64
    };
    let ivf = IvfIndex {
        nlist,
        cluster_dims: DIMS,
        centroids: fit.centroids,
        centroids_mrl: fit.centroids_mrl,
        omeans: fit.omeans,
        cluster_ranges,
        row_perm,
        cluster_radius,
        pass1_secs: pass1_s,
        active_per_block,
        next_id: total_rows as u64,
    };
    save_ivf_index(&cli.out_dir, &all_blocks, &ivf)?;
    fs::write(
        cli.out_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;

    let pass2_s = t_p2.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();
    peak_rss = peak_rss.max(rss_gb());

    let pax_mb = file_mib(&cli.out_dir.join("blocks.bin"));
    let s2_mb = file_mib(&s2_path);
    let rot_mb = file_mib(&cli.out_dir.join("rotation.f32"));
    let ivf_mb = file_mib(&cli.out_dir.join("ivf.json"));
    let pbin_mb = file_mib(&passages_dir.join("passages.bin"));
    let pidx_mb = file_mib(&passages_dir.join("passages.idx"));
    let total_mb = pax_mb + s2_mb + rot_mb + ivf_mb + pbin_mb + pidx_mb;

    println!("=== build_wiki_index complete ===");
    println!("out_dir:       {}", cli.out_dir.display());
    println!("n_docs:        {total_rows}");
    println!("nlist:         {nlist} (omeans={})", ivf.uses_omeans());
    println!("stage2_dims:   {auto_stage2_dims} ({stage2_bpv} B/vec)");
    println!("build_time:    pass1={pass1_s:.1}s pass2={pass2_s:.1}s total={total_s:.1}s");
    println!("peak_rss:      {peak_rss:.2} GiB");
    println!("disk_sizes:");
    println!("  blocks.bin:           {pax_mb:8.2} MiB");
    println!("  stage2.bin:           {s2_mb:8.2} MiB");
    println!("  rotation.f32:         {rot_mb:8.2} MiB");
    println!("  ivf.json:             {ivf_mb:8.2} MiB");
    println!("  passages/passages.bin:{pbin_mb:8.2} MiB");
    println!("  passages/passages.idx:{pidx_mb:8.2} MiB");
    println!(
        "  TOTAL:                {total_mb:8.2} MiB ({:.2} GiB)",
        total_mb / 1024.0
    );
    Ok(())
}
