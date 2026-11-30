//! Build Residual4Bit Stage-2 codes beside the shared IVF Pax index.
//!
//! Usage:
//!   cargo run --release --example build_res4_stage2 -- \
//!     --data data/msmarco_gemma2/1m_bin \
//!     --ivf-dir bench_indexes/ivf_768d_emeans \
//!     --out-dir bench_indexes/ivf_768d_s2_res4

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mrl_index::retrieval_bench::RetrievalBenchData;
use mrl_index::stage2::{Stage2QuantMode, Stage2Store};

fn main() -> anyhow::Result<()> {
    let mut data_dir = PathBuf::from("data/msmarco_gemma2/1m_bin");
    let mut ivf_dir = PathBuf::from("bench_indexes/ivf_768d_emeans");
    let mut out_dir = PathBuf::from("bench_indexes/ivf_768d_s2_res4");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--data" => data_dir = PathBuf::from(args.next().expect("--data value")),
            "--ivf-dir" => ivf_dir = PathBuf::from(args.next().expect("--ivf-dir value")),
            "--out-dir" => out_dir = PathBuf::from(args.next().expect("--out-dir value")),
            other => anyhow::bail!("unknown arg: {other}"),
        }
    }

    prepare_index_dir(&ivf_dir, &out_dir)?;
    let data = RetrievalBenchData::load(&data_dir)?;
    let n = data.n_corpus();
    let dims = data.dims();
    let s2_path = out_dir.join("stage2.bin");
    if s2_path.exists() {
        let existing = Stage2Store::open(&s2_path)?;
        if existing.meta().n == n
            && existing.meta().dims == dims
            && existing.meta().quant_mode == Stage2QuantMode::Residual4Bit
        {
            eprintln!(
                "reuse existing Residual4Bit {} ({} B/vec, {:.1} MB)",
                s2_path.display(),
                existing.bytes_per_vec(),
                existing.file_bytes() as f64 / (1024.0 * 1024.0)
            );
            return Ok(());
        }
        let _ = fs::remove_file(&s2_path);
    }

    eprintln!("encoding Residual4Bit n={n} dims={dims} → {} …", s2_path.display());
    let t0 = Instant::now();
    let store = Stage2Store::build_from_f32_quant(
        &s2_path,
        |i| data.corpus_vector(i),
        n,
        dims,
        Stage2QuantMode::Residual4Bit,
    )?;
    eprintln!(
        "done in {:.1}s — {} B/vec, {:.1} MB",
        t0.elapsed().as_secs_f64(),
        store.bytes_per_vec(),
        store.file_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn prepare_index_dir(src: &Path, out: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(out)?;
    for name in [
        "blocks.bin",
        "ivf.json",
        "eden_fit.json",
        "eden_prefix.json",
    ] {
        let s = src.join(name);
        let d = out.join(name);
        if s.exists() && !d.exists() {
            let _ = symlink(s.canonicalize()?, &d);
        }
    }
    Ok(())
}
