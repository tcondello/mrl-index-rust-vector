//! USearchWiki (`unum-cloud/USearchWiki`) `.f16bin` / `.ibin` streaming helpers.
//!
//! On-disk layouts (little-endian):
//! - `*.body.f16bin`: `u32 n`, `u32 dims`, then `n * dims` `f16` values
//! - `*.body.ground_truth.ibin`: `u32 n`, `u32 k`, then `n * k` `i32` neighbor ids
//!
//! Global flat row ids are the concatenation of all `*.body.f16bin` shards in
//! deterministic sorted `(wiki, stem)` order.

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use half::f16;
use serde::{Deserialize, Serialize};

pub const NOMIC_DIMS: usize = 768;
pub const F16_BYTES: usize = 2;
pub const VEC_BYTES: usize = NOMIC_DIMS * F16_BYTES;
pub const F16BIN_HEADER: usize = 8;
pub const IBIN_HEADER: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardRef {
    /// Relative path under the dataset root, e.g. `nomic-embed-text-v1.5/abwiki/000_00000.body.f16bin`.
    pub body_f16bin: String,
    pub ground_truth_ibin: String,
    pub wiki: String,
    pub stem: String,
    /// Remote size in bytes (from Hub listing); 0 if unknown.
    pub body_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardCatalog {
    pub repo: String,
    pub split: String,
    pub dims: usize,
    pub shards: Vec<ShardRef>,
    /// Approximate total vectors from remote sizes (header-adjusted).
    pub approx_n: u64,
}

impl ShardCatalog {
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let s = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(path, s)
    }

    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let s = fs::read_to_string(path)?;
        serde_json::from_str(&s)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

/// Write Hub catalog JSON by shelling to Python + `huggingface_hub` (no extra Rust deps).
pub fn write_hub_catalog(out: &Path) -> Result<ShardCatalog, String> {
    let py = r#"
import json, sys
from huggingface_hub import list_repo_tree
split = "nomic-embed-text-v1.5"
shards = []
for e in list_repo_tree("unum-cloud/USearchWiki", repo_type="dataset", path_in_repo=split, recursive=True):
    path = getattr(e, "path", "") or ""
    size = getattr(e, "size", 0) or 0
    if not path.endswith(".body.f16bin"):
        continue
    parts = path.split("/")
    wiki = parts[1]
    name = parts[-1]
    stem = name[: -len(".body.f16bin")]
    gt = f"{split}/{wiki}/{stem}.body.ground_truth.ibin"
    shards.append({
        "body_f16bin": path,
        "ground_truth_ibin": gt,
        "wiki": wiki,
        "stem": stem,
        "body_bytes": size,
    })
shards.sort(key=lambda s: (s["wiki"], s["stem"]))
approx = sum(max(0, s["body_bytes"] - 8) // (768 * 2) for s in shards)
cat = {
    "repo": "unum-cloud/USearchWiki",
    "split": split,
    "dims": 768,
    "shards": shards,
    "approx_n": approx,
}
json.dump(cat, open(sys.argv[1], "w"), indent=2)
print(f"shards={len(shards)} approx_n={approx}")
"#;
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let status = Command::new("python3")
        .args(["-c", py, out.to_str().ok_or("catalog path not utf8")?])
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("catalog python failed: {status}"));
    }
    ShardCatalog::load(out).map_err(|e| e.to_string())
}

/// Build a sorted shard catalog from a Hugging Face Hub listing via `hf` CLI metadata
/// (Python helper) or from an already-downloaded tree under `local_root`.
pub fn build_catalog_from_local(local_root: &Path, split: &str) -> std::io::Result<ShardCatalog> {
    let split_dir = local_root.join(split);
    if !split_dir.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("missing split dir {}", split_dir.display()),
        ));
    }
    let mut shards = Vec::new();
    for wiki_ent in fs::read_dir(&split_dir)? {
        let wiki_ent = wiki_ent?;
        if !wiki_ent.file_type()?.is_dir() {
            continue;
        }
        let wiki = wiki_ent.file_name().to_string_lossy().into_owned();
        for file_ent in fs::read_dir(wiki_ent.path())? {
            let file_ent = file_ent?;
            let name = file_ent.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".body.f16bin") {
                continue;
            }
            let stem = name.trim_end_matches(".body.f16bin").to_string();
            let body = format!("{split}/{wiki}/{name}");
            let gt = format!("{split}/{wiki}/{stem}.body.ground_truth.ibin");
            let body_bytes = file_ent.metadata()?.len();
            shards.push(ShardRef {
                body_f16bin: body,
                ground_truth_ibin: gt,
                wiki: wiki.clone(),
                stem,
                body_bytes,
            });
        }
    }
    shards.sort_by(|a, b| (&a.wiki, &a.stem).cmp(&(&b.wiki, &b.stem)));
    let approx_n = shards
        .iter()
        .map(|s| s.body_bytes.saturating_sub(F16BIN_HEADER as u64) / VEC_BYTES as u64)
        .sum();
    Ok(ShardCatalog {
        repo: "unum-cloud/USearchWiki".into(),
        split: split.into(),
        dims: NOMIC_DIMS,
        shards,
        approx_n,
    })
}

/// Download one Hub file into `local_root` via the `hf` CLI. Returns the local path.
pub fn hf_download_file(repo: &str, repo_file: &str, local_root: &Path) -> Result<PathBuf, String> {
    let dest = local_root.join(repo_file);
    if dest.is_file() {
        return Ok(dest);
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let status = Command::new("hf")
        .args([
            "download",
            repo,
            "--repo-type",
            "dataset",
            "--include",
            repo_file,
            "--local-dir",
            local_root
                .to_str()
                .ok_or_else(|| "local_root not utf8".to_string())?,
        ])
        .status()
        .map_err(|e| format!("failed to spawn hf: {e}"))?;
    if !status.success() {
        return Err(format!("hf download failed for {repo_file}: {status}"));
    }
    if !dest.is_file() {
        return Err(format!("hf download missing {}", dest.display()));
    }
    Ok(dest)
}

/// Delete a local file if present (best-effort).
pub fn try_remove(path: &Path) {
    let _ = fs::remove_file(path);
}

#[derive(Debug)]
pub struct F16BinReader {
    pub path: PathBuf,
    pub n: usize,
    pub dims: usize,
    reader: BufReader<File>,
}

impl F16BinReader {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path)?;
        let mut hdr = [0u8; F16BIN_HEADER];
        file.read_exact(&mut hdr)?;
        let n = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let dims = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        if dims != NOMIC_DIMS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "expected dims={NOMIC_DIMS}, got {dims} in {}",
                    path.display()
                ),
            ));
        }
        let meta_len = file.metadata()?.len() as usize;
        let expected = F16BIN_HEADER + n * dims * F16_BYTES;
        if meta_len < expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{} size {meta_len} < expected {expected} (n={n})",
                    path.display()
                ),
            ));
        }
        Ok(Self {
            path,
            n,
            dims,
            reader: BufReader::with_capacity(1 << 20, file),
        })
    }

    /// Read the next vector as f32 into `out` (len == dims). Returns false at EOF of vectors.
    pub fn read_next_f32(&mut self, out: &mut [f32]) -> std::io::Result<bool> {
        debug_assert_eq!(out.len(), self.dims);
        let mut buf = vec![0u8; self.dims * F16_BYTES];
        match self.reader.read_exact(&mut buf) {
            Ok(()) => {
                for i in 0..self.dims {
                    let bits = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
                    out[i] = f16::from_bits(bits).to_f32();
                }
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Convert a batch of raw f16 bytes (no header) into f32 rows.
    pub fn decode_batch_f16_bytes(bytes: &[u8], dims: usize, out: &mut [f32]) {
        let n = bytes.len() / (dims * F16_BYTES);
        debug_assert_eq!(out.len(), n * dims);
        for i in 0..n * dims {
            let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            out[i] = f16::from_bits(bits).to_f32();
        }
    }
}

/// Streaming reader that yields f32 batches without materializing the shard.
pub struct F16BinBatchIter {
    reader: F16BinReader,
    batch: usize,
    remaining: usize,
    f16_buf: Vec<u8>,
    f32_buf: Vec<f32>,
}

impl F16BinBatchIter {
    pub fn new(reader: F16BinReader, batch: usize) -> Self {
        let batch = batch.max(1);
        let dims = reader.dims;
        let remaining = reader.n;
        Self {
            reader,
            batch,
            remaining,
            f16_buf: vec![0u8; batch * dims * F16_BYTES],
            f32_buf: vec![0.0f32; batch * dims],
        }
    }

    pub fn dims(&self) -> usize {
        self.reader.dims
    }

    /// Returns a slice of `rows * dims` f32 values (row-major), or `None` at end.
    pub fn next_batch(&mut self) -> std::io::Result<Option<&[f32]>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        let take = self.batch.min(self.remaining);
        let nbytes = take * self.reader.dims * F16_BYTES;
        self.reader.reader.read_exact(&mut self.f16_buf[..nbytes])?;
        F16BinReader::decode_batch_f16_bytes(
            &self.f16_buf[..nbytes],
            self.reader.dims,
            &mut self.f32_buf[..take * self.reader.dims],
        );
        self.remaining -= take;
        Ok(Some(&self.f32_buf[..take * self.reader.dims]))
    }
}

#[derive(Debug)]
pub struct GroundTruthIbin {
    pub path: PathBuf,
    pub n: usize,
    pub k: usize,
    mmap: memmap2::Mmap,
}

impl GroundTruthIbin {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        if mmap.len() < IBIN_HEADER {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "ibin too small",
            ));
        }
        let n = u32::from_le_bytes(mmap[0..4].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(mmap[4..8].try_into().unwrap()) as usize;
        let expected = IBIN_HEADER + n * k * 4;
        if mmap.len() < expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("ibin size {} < expected {expected}", mmap.len()),
            ));
        }
        Ok(Self { path, n, k, mmap })
    }

    /// Neighbor ids for local row `i` (length `k`).
    pub fn row(&self, i: usize) -> &[i32] {
        debug_assert!(i < self.n);
        let start = IBIN_HEADER + i * self.k * 4;
        bytemuck::cast_slice(&self.mmap[start..start + self.k * 4])
    }
}

/// Append raw f16 vectors (no header) from an open `.f16bin` into `corpus_f16`.
/// Returns number of vectors appended.
pub fn append_f16bin_to_corpus(src: &Path, corpus_f16: &mut File) -> std::io::Result<usize> {
    let reader = F16BinReader::open(src)?;
    let n = reader.n;
    let mut buf = vec![0u8; (1 << 20).max(VEC_BYTES)];
    // Position already past header inside BufReader — drain via underlying file is awkward;
    // re-open and skip header for bulk copy.
    let mut raw = File::open(src)?;
    raw.seek(SeekFrom::Start(F16BIN_HEADER as u64))?;
    let mut left = n * VEC_BYTES;
    while left > 0 {
        let take = left.min(buf.len());
        raw.read_exact(&mut buf[..take])?;
        corpus_f16.write_all(&buf[..take])?;
        left -= take;
    }
    let _ = reader;
    Ok(n)
}

/// Read one f16 vector at global row `i` from concatenated `corpus.f16` into `out` f32.
pub fn read_corpus_row_f32(
    corpus: &mut File,
    row: u64,
    dims: usize,
    out: &mut [f32],
) -> std::io::Result<()> {
    debug_assert_eq!(out.len(), dims);
    let mut buf = vec![0u8; dims * F16_BYTES];
    corpus.seek(SeekFrom::Start(row * (dims * F16_BYTES) as u64))?;
    corpus.read_exact(&mut buf)?;
    for i in 0..dims {
        let bits = u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
        out[i] = f16::from_bits(bits).to_f32();
    }
    Ok(())
}

/// Reservoir-sample update: keep `sample_cap` f32 rows (row-major flat).
#[allow(clippy::too_many_arguments)]
pub fn reservoir_update(
    sample: &mut Vec<f32>,
    sample_rows: &mut usize,
    sample_cap: usize,
    dims: usize,
    rows: &[f32],
    n_rows: usize,
    seen: &mut u64,
    rng: &mut impl rand::Rng,
) {
    for r in 0..n_rows {
        let row = &rows[r * dims..(r + 1) * dims];
        *seen += 1;
        if *sample_rows < sample_cap {
            sample.extend_from_slice(row);
            *sample_rows += 1;
        } else {
            let j = rng.gen_range(0..*seen);
            if j < sample_cap as u64 {
                let dest = (j as usize) * dims;
                sample[dest..dest + dims].copy_from_slice(row);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abwiki_header_roundtrip() {
        let root = PathBuf::from("bench_data/usearchwiki");
        let path = root.join("nomic-embed-text-v1.5/abwiki/000_00000.body.f16bin");
        if !path.is_file() {
            return;
        }
        let mut r = F16BinReader::open(&path).expect("open");
        assert_eq!(r.dims, 768);
        assert!(r.n > 0);
        let mut v = vec![0.0f32; 768];
        assert!(r.read_next_f32(&mut v).unwrap());
        let n2: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(n2 > 0.5 && n2 < 1.5, "norm={n2}");
    }

    #[test]
    fn abwiki_ibin_header() {
        let path = PathBuf::from(
            "bench_data/usearchwiki/nomic-embed-text-v1.5/abwiki/000_00000.body.ground_truth.ibin",
        );
        if !path.is_file() {
            return;
        }
        let gt = GroundTruthIbin::open(&path).expect("gt");
        assert_eq!(gt.k, 100);
        assert_eq!(gt.n, 6064);
        let row = gt.row(0);
        assert_eq!(row.len(), 100);
    }
}
