//! Zero-OOM streaming build from raw binary `f16` embeddings + TSV texts.

use std::fs::File;
use std::io::Write;

use half::f16;
use mrl_index::{BuildFromFilesOpts, MrlDatabase, SearchOpts, StreamDtype, TextsFormat};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let work = tempfile::tempdir()?;
    let (n, dims) = (256, 256);

    // Write a sample f16 binary embedding shard + TSV text file
    let vec_path = work.path().join("docs.f16bin");
    let tsv_path = work.path().join("docs.tsv");
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut query = vec![0.0f32; dims];
    {
        let mut vf = File::create(&vec_path)?;
        let mut tf = File::create(&tsv_path)?;
        for i in 0..n {
            let mut row: Vec<f32> = (0..dims).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut row {
                *x /= norm;
                vf.write_all(&f16::from_f32(*x).to_le_bytes())?;
            }
            if i == 42 {
                query.copy_from_slice(&row);
            }
            writeln!(tf, "{i}\tStreaming passage #{i}")?;
        }
    }

    // Stream directly from disk into an on-disk index directory
    let idx_dir = work.path().join("streaming_idx");
    let db = MrlDatabase::build_from_files(
        &idx_dir,
        &vec_path,
        dims,
        StreamDtype::F16,
        BuildFromFilesOpts {
            texts_path: Some(&tsv_path),
            texts_format: TextsFormat::Tsv,
            nlist: Some(16),
            sample_size: 256,
        },
    )?;

    let res = db.search(&query, SearchOpts::default())?;
    println!(
        "Streaming build complete ({} vecs); top hit id={} text={:?}",
        db.len(),
        res.hits[0].id,
        res.hits[0].text
    );
    Ok(())
}
