# mrl-index

Local-first **bitplane-transposed** vector, metadata, and text retrieval engine in Rust (with native Python bindings), designed for high-recall disk-backed search across text, image, audio, and multimodal embeddings on laptops and small cloud VMs.

[![CI](https://github.com/tcondello/mrl-index-rust-vector/actions/workflows/ci.yml/badge.svg)](https://github.com/tcondello/mrl-index-rust-vector/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/tcondello/mrl-index-rust-vector)](https://github.com/tcondello/mrl-index-rust-vector/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tcondello/mrl-index-rust-vector/blob/main/notebooks/colab_quickstart.ipynb)
[![Hugging Face Dataset](https://img.shields.io/badge/HF%20Index-6.41M%20Wikipedia-yellow?logo=huggingface)](https://huggingface.co/datasets/astr010/enwiki-embeddinggemma2-mrl-index)

---

## Why `mrl-index`?

Most vector engines force a choice between `10–190 GiB` of RAM (`HNSW` / `RefineFlat`) or degraded `< 0.75 R@10` recall (`1-bit` IVF), and treat metadata filtering, text storage, and live updates as external services.

`mrl-index` ships a single self-contained, zero-daemon directory format with locked production defaults:

- **Ultra-Low Query RAM (`64 B/vec`):** `PaxBlock64` v2 bitplane-transposed macro-blocks (`4 KiB` aligned, `64` vectors/block) with `AVX2`, `AVX-512`, and Apple Silicon `NEON` FastScan.
- **Works With Any Dense or Matryoshka Model (Standard Reference: `jinaai/jina-embeddings-v5.1-omni-nano`):** Mandatory zero-mean covariance SVD rotation (`Q_init ∈ O(d)`) concentrates variance into leading coordinates and auto-detects effective Stage-2 rank (`stage2_dims`, e.g., `512` on `embeddinggemma-2`, `640` on `CLIP-ViT-L/14`, `768` on `nomic-embed-text-v1.5` / `jina-embeddings-v5.1-omni-nano`)—exact inner-product invariance across text, image, audio, and video models.
- **Disk-Backed `Int8` Stage-2 (`0 GiB` Extra RAM):** Coalesced `ParallelPread` (default) or Linux `io_uring` lookahead reranks only the Stage-1 shortlist (`shortlist_cand >= 256`), with optional 4 KiB page-aligned Stage-2 `v3` (`512 B/vec`, `0.00%` split-page reads).
- **Exact Single-Stage Roaring-Bitmap Metadata Filtering:** Composable `FilterExpr` (`Eq`, `In`, `Range`, `And`, `Or`, `Not`) intersected directly with `PaxBlock64`'s 64-bit active mask, plus **3-regime selectivity-adaptive routing** (direct Stage-2 bypass at ultra-low selectivity, IVF bypass at low selectivity, masked IVF scan at medium/high selectivity) with `0%` overhead when unfiltered.
- **Built-In `FSST` Text Store & Live WAL:** Native byte-exact UTF-8 passage compression (`~18 µs` top-10 fetch), `< 1 ms` live WAL inserts (`DeltaBuffer`), soft deletes, `ConcurrentMrlDatabase` with non-blocking shadow background compaction, and fast `ivf.bin` + `mmap` `blocks.bin` loading.
- **Hardened for Untrusted Indexes:** `open()` enforces path confinement (`dict_file`), checked header arithmetic, bounded allocations, cross-file shape validation, and optional `PaxBlock64` CRC32 verification so downloaded indexes from Hugging Face Hub or S3 cannot panic or OOM the host process.

```
Query (f32[D]) + Optional FilterExpr
  ─► Q_init GEMV (0.054 ms, zero-alloc scratch)
  ─► 3-Regime Routing (IVF / o-means + PaxBlock64 v2 64-bit active mask) ─► shortlist (1,024)
  ─► Auto-rank Int8 Stage-2 (coalesced ParallelPread / AVX-512 / NEON / io_uring) ─► top-k
  ─► Native FSST passages.bin O(1) LBA-sorted fetch (0.018 ms) ─► top-k UTF-8 passages
```

---

## Quick Start

### Rust (`MrlDatabase` + `FilterExpr` + `ConcurrentMrlDatabase`)

```rust
use mrl_index::{
    ConcurrentMrlDatabase, FilterExpr, MetadataValue, MrlDatabase, SearchOpts,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (n, dims) = (256, 768);
    let vecs: Vec<f32> = (0..n * dims)
        .map(|i| (((i * 2654435761) % 1000) as f32 / 500.0) - 1.0)
        .collect();
    let texts: Vec<String> = (0..n).map(|i| format!("Doc #{i}: local-first MRL retrieval")).collect();

    // 1. Build (auto-fits SVD Q_init, EDEN prefix, IVF, auto-rank Int8 Stage-2 & FSST)
    let mut db = MrlDatabase::build_from_slice("./my-index", &vecs, n, dims, Some(&texts), None)?;

    // 2. Search with text return & optional exact metadata filter
    let res = db.search(&vecs[7 * dims..8 * dims], SearchOpts::default())?;
    println!("top hit: id={} score={:.4} text={:?}", res.hits[0].id, res.hits[0].score, res.hits[0].text);

    // 3. Live WAL insert, soft-delete, compact, and stage-ceiling diagnostics
    let new_id = db.add(&vecs[..dims], Some("Fresh live doc"), 1000, 0)?;
    let _diag = db.explain_search(&vecs[..dims], SearchOpts::default(), None)?;
    db.delete(new_id)?;
    db.compact()?;

    // 4. Optional thread-safe wrapper with non-blocking shadow background compaction
    let _cdb = ConcurrentMrlDatabase::new(db, 4096);
    let _expr = FilterExpr::Eq { field: "lang".into(), value: MetadataValue::Str("rust".into()) };
    Ok(())
}
```

Plug in any custom text, image, audio, or video encoder via the `VectorEmbedder` trait (`EmbedInput::{Text, ImageBytes, AudioPcm, VideoFrame, Custom}`), or run the included examples:

```bash
cargo run --release --example quickstart
cargo run --release --example streaming_build
cargo run --release --example custom_embedder
```

### Python (`mrl_index`)

```bash
pip install maturin numpy
RUSTFLAGS="-C target-cpu=native" maturin develop --release --manifest-path python/Cargo.toml
```

```python
import numpy as np
from mrl_index import MrlIndex

vecs = np.random.randn(512, 768).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
texts = [f"Doc #{i}: local-first Matryoshka retrieval" for i in range(512)]
meta = [{"category": "rust" if i % 2 == 0 else "python", "year": 2024 + (i % 3)} for i in range(512)]

# Build in-memory or stream directly from f16/f32 files via MrlIndex.build_from_files(...)
idx = MrlIndex.build("./my_index", vecs, texts=texts, metadata=meta)

ids, scores, hits = idx.search(
    vecs[6],
    k=5,
    filter={"and": [{"eq": {"field": "category", "value": "rust"}}, {"range": {"field": "year", "min": 2025}}]},
)
diag = idx.explain_search(vecs[6], k=5)  # per-stage µs timings & recall ceilings
idx.delete(6)
idx.compact()
```

### CLI

```bash
cargo build --release --features cli
./target/release/mrl-index demo --docs 2048
./target/release/mrl-index bench --blocks 2048
```

---

## Verified Benchmarks

All results below report canonical `k-recall@k`, clean-process **Query RAM** and **Build RAM**, and keep Linux x86_64 (`1T`/`4T`) and Apple Silicon (`12T`) runs strictly separated.

### Table 1 — Linux Cloud VM (`v0.4.0` Release Validation: LoTTE `2.43M` + LAION-10M)

> **Hardware:** `4` vCPU Intel Xeon (`AVX2`/`AVX-512`/`FMA`), `15 GiB` RAM (zero swap), Linux `6.12`, native build (`-C target-cpu=native`), warm cache, sequential queries. Both indexes built via streaming `MrlIndex.build_from_files`.

| Dataset | Scale (`N × D`) | Auto `stage2_dims` | Build (s) | Peak Build RAM | Query RAM | Disk | Operating Point | `1T` p50 / QPS | `4T` p50 / QPS | `R@10` | `R@100` | `Search S@5` |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| **LoTTE pooled/dev** (`embeddinggemma-2` + FSST text) | `2,428,854 × 768` | `512` | `85.0 s` | **`1.50 GiB`** | **`0.31 GiB`** | `1.42` vec + `1.29` FSST = `2.71 GiB` | `np64 / sl512` | `0.88 ms` / `1,085` | `0.61 ms` / `1,547` | `0.9170` | `0.7998` | `0.6612` |
| **LoTTE pooled/dev** (`embeddinggemma-2` + FSST text) | `2,428,854 × 768` | `512` | `85.0 s` | **`1.50 GiB`** | **`0.31 GiB`** | `1.42` vec + `1.29` FSST = `2.71 GiB` | `np256 / sl1024` | `2.01 ms` / `492` | `1.17 ms` / `814` | **`0.9594`** | **`0.8977`** | **`0.6738`** |
| **LAION-10M** (`CLIP-ViT-L/14`, vectors only) | `10,120,191 × 768` | `640` | `201.7 s` | **`2.85 GiB`** | **`0.71 GiB`** | `6.87 GiB` | `np64 / sl512` | `2.07 ms` / `480` | `0.92 ms` / `1,048` | `0.9031` | `0.8105` | — |
| **LAION-10M** (`CLIP-ViT-L/14`, vectors only) | `10,120,191 × 768` | `640` | `201.7 s` | **`2.85 GiB`** | **`0.71 GiB`** | `6.87 GiB` | `np128 / sl4096` | `7.55 ms` / `132` | `3.16 ms` / `311` | **`0.9516`** | **`0.9477`** | — |

*(On a smaller `2` vCPU / `7.8 GiB` RAM VM, the same streaming builder completes LAION-10M at **`2.61 GiB` Peak Build RAM** and **`0.69 GiB` Query RAM** without OOM.)*

---

### Table 2 — 6.41M English Wikipedia Live Demo (`< 1 GiB` Query RAM on Free Colab)

> **Try it now:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tcondello/mrl-index-rust-vector/blob/main/notebooks/colab_quickstart.ipynb) (Free 12 GB Runtime) · **Prebuilt Index (`6.61 GiB` total on Hugging Face Hub):** [`astr010/enwiki-embeddinggemma2-mrl-index`](https://huggingface.co/datasets/astr010/enwiki-embeddinggemma2-mrl-index)
>
> **Hardware (Separate Platform from Table 1):** Apple M3 Pro (`12` vCPUs, ARM64 NEON, `36.0 GiB` RAM, macOS) · **Dataset:** `wikimedia/wikipedia` (`20231101.en`, `N = 6,407,418`, `d = 768`, `google/embeddinggemma-2`, `Q = 12` held-out queries, `k = 100`, exact FP32 top-100 ground truth). `mrl-index` and `FAISS` ran `12T` (with `mrl-index` also decompressing all 100 `FSST` UTF-8 Wikipedia passages/query); `kANNolo 0.19.0` ran `1T` native NEON.

| System | Config | Text Included? | Build (s) | Peak Build RAM (GiB) | Disk (GiB) | Open (ms) | Clean Query RAM (GiB) | Search Param | Mean (ms) | p99 (ms) | `R@10` | `R@100` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **`mrl-index`** | **`Pax v2 + Q_init + Int8 512-d (ParallelPread)` + `FSST`** | **Yes (6.41M UTF-8)** | **`121.6`** | **`3.22`** | `3.63` vec / `6.61` total | **`374.7`** | **`0.86`** (`883.8 MiB`) | `np64, sl1024` (`12T`) | **`2.720`** | **`3.442`** | **`0.8250`** | `0.7250` |
| **`mrl-index`** | **`Pax v2 + Q_init + Int8 512-d (ParallelPread)` + `FSST`** | **Yes (6.41M UTF-8)** | **`121.6`** | **`3.22`** | `3.63` vec / `6.61` total | **`374.7`** | **`0.86`** (`883.8 MiB`) | `np128, sl1024` (`12T`) | `4.811` | `7.184` | **`0.8250`** | `0.7633` |
| `FAISS 1.16.0` | `IVF4096,PQ64` | No | `210.9` | `16.58` | `0.44` | `74.1` | `0.48` | `nprobe=64` (`12T`) | `1.771` | `2.033` | `0.4500` | `0.4367` |
| `FAISS 1.16.0` | `IVF4096,RaBitQ` (1-bit) | No | `109.1` | `16.73` | `0.68` | `99.5` | `0.72` | `nprobe=64` (`12T`) | `2.762` | `3.058` | `0.6500` | `0.6442` |
| `FAISS 1.16.0` | `IVF4096,RaBitQ4` (4-bit) | No | `161.9` | `15.96` | `2.47` | `404.3` | `2.52` | `nprobe=128` (`12T`) | `9.055` | `9.802` | `0.8083` | `0.8192` |
| `FAISS 1.16.0` | `HNSW32` (`efConstruction=40`) | No | `1,080.6` | `24.25` | `19.96` | `6,065.4` | `10.09`* | `efSearch=128` (`12T`) | `0.809` | `1.395` | `0.9750` | `0.9133` |
| `kANNolo 0.19.0` | `IVF4096, RaBitQ(1)` | No | `342.9` | `25.11` | `0.65` | `386.2` | `0.65` | `nprobe=64` (`1T`) | `0.839` | `0.950` | `0.4833` | `0.3925` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200) + RaBitQ(4)` | No | `4,114.0` | `24.06` | `2.94` | `3,133.8` | `2.94` | `ef_search=128` (`1T`) | `1.062` | `1.656` | `0.9500` | `0.9275` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200) + RaBitQ(1) → Rerank(f16)` | No | `3,894.4` | `24.64` | `10.38` | `17,460.2` | `3.40`† | `ef128, cand256` (`1T`) | `0.472` | `0.616` | `0.9917` | `0.7092` |

- **\* / † macOS Physical Memory Caveat:** `FAISS HNSW32` (`19.96 GiB` graph) and `kANNolo Rerank(f16)` (`10.38 GiB` `nbytes`, `17.5 s` cold open) report lower physical resident memory over `Q = 12` queries due to macOS lazy paging and memory compression, whereas `mrl-index` genuinely keeps only `0.86 GiB` in RAM (`stage2.bin` stays on NVMe).
- **Trade-Off:** When an entire static graph fits in RAM and no text store or live inserts are needed, HNSW reaches sub-millisecond latency at `5–8×` higher Build RAM and `9–34×` slower builds. `mrl-index` targets bounded RAM, fast streaming builds, live WAL updates, exact filtering, and native text return.

---

### Table 3 — 61.55M `USearchWiki` Scale Frontier (`15.6 GiB` Zero-Swap Linux VM & `36 GiB` Laptop)

> **Dataset:** `unum-cloud/USearchWiki` (`nomic-embed-text-v1.5`, `N = 61,550,610`, `d = 768`, `Q = 1,000`, `nlist = 16,384`, `nprobe = 64`).

| Platform | System | Config | Status | `R@10` | Mean Latency | QPS | Query RAM | Notes |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **Linux 4×Xeon (`15.6 GiB`, 0 swap)** | **`mrl-index`** | **`Pax v2 + Int8 ParallelPread (sl1024, 4T)`** | **OK** | **`0.858`** | **`7.79 ms`** | **`128`** | **`~4.0 GiB`** | **`0.62 GiB` Peak Build RAM** |
| **Linux 4×Xeon (`15.6 GiB`, 0 swap)** | `FAISS 1.16.0` | `IVF-RaBitQ (1b)` (no rerank, `4T`) | **OK** | `0.6617` | `26.0 ms` | `38.5` | `~6.7 GiB` | `RefineFlat` / `HNSW32` / `kANNolo` all **`OOM`** (`90–191 GiB` req) |
| **Apple M3 Pro (`36 GiB`, `12T`)** | **`mrl-index`** | **`Pax v2 + Int8 ParallelPread (sl1024 / sl2048)`** | **OK** | **`0.8564` / `0.8902`** | **`3.76` / `7.90 ms`** | **`266` / `127`** | **`3.90 GiB`** | `18.0 min` build (`FAISS SQ8`/`HNSW32` **`OOM`**) |
| **Apple M3 Pro (`36 GiB`, `12T`)** | `FAISS 1.16.0` | `IVF-RaBitQ (1b)` (no rerank) | **OK** | `0.7416` | `9.99 ms` | `100` | `6.66 GiB` | `32.3 min` build |

---

### Table 4 — 37M `FineWeb-Edu` (`google/embeddinggemma-2`, Auto-Rank `stage2_dims = 512`)

> **Dataset:** `astr010/fineweb-edu-100m-embeddinggemma2` (`N = 37,000,000`, `d = 768`, `Q = 1,000`, `nlist = 8,192`, `sl = 1024`, auto-rank `stage2_dims = 512` / `516 B/vec`).

| Platform | Config | Stage-2 I/O | `R@10` | Steady Mean (ms) | QPS | Query RAM | Build |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Linux 4×Xeon (`15.6 GiB`, `4T`)** | **`mrl-index` (`np64` / `np128`)** | **`ParallelPread`** | **`0.9486` / `0.9559`** | **`1.64` / `2.37 ms`** | **`609` / `423`** | **`2.40 GiB`** | `9.7 min` (`7.43 GiB` Peak Build RAM) |
| **Apple M3 Pro (`36 GiB`, `12T`)** | **`mrl-index` (`np64` / `np128`)** | **`ParallelPread`** | **`0.9524` / `0.9575`** | `12.43` / `14.67 ms` | `80.5` / `68.2` | **`3.00 GiB`** | `9.7 min` (`5.66 GiB` Peak Build RAM) |
| **Apple M3 Pro (`36 GiB`, `12T`)** | `mrl-index` (`np128`, warm) | `MmapPrefault` | `0.9573` | **`4.61 ms`** | **`217.0`** | `16.98 GiB` | `p99 = 5.88 ms` |

---

## On-Disk Layout (`MrlDatabase` / `MrlIndex`)

Every index is a self-contained directory—copying or downloading the directory preserves vectors, metadata, live WAL, and compressed texts:

| Path | Role |
| :--- | :--- |
| `config.json` | Persisted `EngineConfig` (`embed_dims`, `ivf_nlist`, `stage2_*`, `wal_sync_all`, etc.) |
| `rotation.f32` / `rotation.json` | Mandatory orthogonal SVD matrix `Q ∈ O(d)` + auto-rank `recommended_stage2_dims` |
| `eden_prefix.json` | EDEN-prod 4-bit prefix quantizer parameters |
| `blocks.bin` | Contiguous 4 KiB `PaxBlock64` v2 slabs (`64 B/vec`), `mmap`-loaded (`MAP_PRIVATE`) |
| `ivf.bin` *(or legacy `ivf.json`)* | Binary IVF / `o-means` centroids, `cluster_ranges`, `row_perm`, and monotonic `next_id` |
| `stage2.bin` | Auto-rank `Int8` Stage-2 codes (`v2`: `516 B/vec` @ 512-d; opt-in `v3`: 4 KiB page-aligned `512 B/vec`) |
| `metadata.bin` *(optional)* | Physical-slot-aligned Roaring-bitmap metadata index + opt-in sorted numeric range columns |
| `delta/delta.wal` | CRC32-framed append-only WAL for live inserts and tombstones (`wal_sync_all` opt-in or `sync_delta()`) |
| `passages/` | Optional native `FSST`-compressed UTF-8 passages (`passages.bin`, `.idx`, `fsst.table`, `manifest.json`) |

---

## Linux Cold / NVMe Profile (`Stage2IoMode::IoUring`) & Feature Flags

- **Default (`Stage2IoMode::ParallelPread`):** Portable lowest warm working-set Stage-2 latency across macOS and Linux (with adjacent-row read coalescing and `1T` sequential fast path).
- **Cold NVMe Linux (`EngineConfig::linux_cold_nvme_profile()`):** Opts into `Stage2IoMode::IoUring` + `LiveIvfIndex::query_vector_lookahead` (`330` vs. `118` cold QPS on 6.41M EnWiki, `2.8×`; falls back automatically to `ParallelPread` on non-Linux hosts).
- **Cargo Features (`default = []`):**
  - `embed-gemma`: Optional local `Gemma2Embedder` (`VectorEmbedder` impl) + `PrefixKVCache`.
  - `cli`: Builds the `mrl-index` binary (`clap`, `anyhow`, `embed-gemma`).
  - `ablation`: Paper-ablation switches (`MidCodec::EdenB1`, `StrataDepth::L0Only`, unrotated bypass).

## Docs

| Doc | Topic |
| :--- | :--- |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | Architecture overview |
| [`docs/ON_DISK_FORMAT.md`](docs/ON_DISK_FORMAT.md) | Byte-level on-disk layout & crash-recovery spec |
| [`docs/PRIMITIVES_AND_COMPOSITION.md`](docs/PRIMITIVES_AND_COMPOSITION.md) | Scan stages & pipeline composition |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Development workflow & verification gates |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history |
| [`benchmarks/SKILL.md`](benchmarks/SKILL.md) | Canonical benchmarking playbook & metric definitions |
