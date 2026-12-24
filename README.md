# mrl-index

Local-first **bitplane-transposed** vector + text retrieval engine in Rust, vertically co-designed for `google/embeddinggemma-2` and disk-backed billion-scale RAG on commodity laptops and zero-swap VMs.

**License:** MIT (`LICENSE`) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tcondello/mrl-index-rust-vector/blob/main/notebooks/colab_quickstart.ipynb) · [![Hugging Face Dataset](https://img.shields.io/badge/HF%20Index-6.41M%20Wikipedia-yellow?logo=huggingface)](https://huggingface.co/datasets/astr010/enwiki-embeddinggemma2-mrl-index)

---

## 6.41M English Wikipedia Live Demo (`< 1 GiB` RAM on Free Colab)

> **Try it now:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tcondello/mrl-index-rust-vector/blob/main/notebooks/colab_quickstart.ipynb) (Free 12 GB Runtime) · **Prebuilt Index (`6.61 GiB` total on Hugging Face Hub):** [`astr010/enwiki-embeddinggemma2-mrl-index`](https://huggingface.co/datasets/astr010/enwiki-embeddinggemma2-mrl-index)
>
> All **6,407,418 English Wikipedia articles** (`20231101.en`, title + lead text, `google/embeddinggemma-2` 768-d) + `FSST`-compressed UTF-8 passages open in **`374.7 ms`** (**`0.75 GiB` Query RAM** on free 12.7 GiB Colab / **`0.86 GiB`** on Apple M3 Pro) and search in **`2.72 ms` mean (`3.44 ms` p99)** with **`< 10 ms` live `idx.add()`**.

### 3-Way Comparison — 6.41M English Wikipedia (`mrl-index` vs. `FAISS 1.16.0` vs. `kANNolo 0.19.0`)

> **Hardware:** Apple M3 Pro (`12` vCPUs, ARM64 NEON, `36.0 GiB` RAM, macOS) · **Dataset:** `wikimedia/wikipedia` (`20231101.en`, `N = 6,407,418`, `d = 768`, `google/embeddinggemma-2`, `Q = 12` held-out queries, `k = 100`, exact FP32 GA102 top-100 ground truth; external benchmark run).

| System | Config | Text Included? | Build (s) | Peak Build RAM (GiB) | Disk (GiB) | Open (ms) | Clean Query RAM (GiB) | Search Param | Mean (ms) | p99 (ms) | `R@10` | `R@100` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **`mrl-index`** | **`Pax v2 + Q_init + Int8 512-d (ParallelPread)` + `FSST`** | **Yes (6.41M UTF-8)** | **`121.6`** | **`3.22`** | `3.63` vec / `6.61` total | **`374.7`** | **`0.86`** (`883.8 MiB`) | `np64, sl1024` | **`2.720`** | **`3.442`** | **`0.8250`** | `0.7250` |
| **`mrl-index`** | **`Pax v2 + Q_init + Int8 512-d (ParallelPread)` + `FSST`** | **Yes (6.41M UTF-8)** | **`121.6`** | **`3.22`** | `3.63` vec / `6.61` total | **`374.7`** | **`0.86`** (`883.8 MiB`) | `np128, sl1024` | `4.811` | `7.184` | **`0.8250`** | `0.7633` |
| `FAISS 1.16.0` | `IVF4096,PQ64` | No | `210.9` | `16.58` | `0.44` | `74.1` | `0.48` | `nprobe=64` | `1.771` | `2.033` | `0.4500` | `0.4367` |
| `FAISS 1.16.0` | `IVF4096,PQ64` | No | `210.9` | `16.58` | `0.44` | `74.1` | `0.48` | `nprobe=128` | `3.243` | `3.584` | `0.4667` | `0.4450` |
| `FAISS 1.16.0` | `IVF4096,RaBitQ` (1-bit) | No | `109.1` | `16.73` | `0.68` | `99.5` | `0.72` | `nprobe=64` | `2.762` | `3.058` | `0.6500` | `0.6442` |
| `FAISS 1.16.0` | `IVF4096,RaBitQ` (1-bit) | No | `109.1` | `16.73` | `0.68` | `99.5` | `0.72` | `nprobe=128` | `5.256` | `5.607` | `0.6917` | `0.6783` |
| `FAISS 1.16.0` | `IVF4096,RaBitQ4` (4-bit) | No | `161.9` | `15.96` | `2.47` | `404.3` | `2.52` | `nprobe=64` | `4.819` | `5.520` | `0.7500` | `0.7650` |
| `FAISS 1.16.0` | `IVF4096,RaBitQ4` (4-bit) | No | `161.9` | `15.96` | `2.47` | `404.3` | `2.52` | `nprobe=128` | `9.055` | `9.802` | `0.8083` | `0.8192` |
| `FAISS 1.16.0` | `HNSW32` (`efConstruction=40`) | No | `1,080.6` | `24.25` | `19.96` | `6,065.4` | `10.09`* | `efSearch=64` | `0.454` | `0.668` | `0.9750` | `0.8817` |
| `FAISS 1.16.0` | `HNSW32` (`efConstruction=40`) | No | `1,080.6` | `24.25` | `19.96` | `6,065.4` | `10.09`* | `efSearch=128` | `0.809` | `1.395` | `0.9750` | `0.9133` |
| `kANNolo 0.19.0` | `IVF4096, RaBitQ(1)` | No | `342.9` | `25.11` | `0.65` | `386.2` | `0.65` | `nprobe=64` (1T) | `0.839` | `0.950` | `0.4833` | `0.3925` |
| `kANNolo 0.19.0` | `IVF4096, RaBitQ(1)` | No | `342.9` | `25.11` | `0.65` | `386.2` | `0.65` | `nprobe=128` (1T) | `1.564` | `1.921` | `0.4833` | `0.3983` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200, compressed) + RaBitQ(1)` | No | `4,003.9` | `25.56` | `1.22` | `2,168.8` | `1.22` | `ef_search=64` (1T) | `0.206` | `0.356` | `0.5417` | `0.4983` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200, compressed) + RaBitQ(1)` | No | `4,003.9` | `25.56` | `1.22` | `2,168.8` | `1.22` | `ef_search=128` (1T) | `0.358` | `0.545` | `0.5250` | `0.4733` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200, compressed) + RaBitQ(4)` | No | `4,114.0` | `24.06` | `2.94` | `3,133.8` | `2.94` | `ef_search=64` (1T) | `0.598` | `1.020` | `0.9500` | `0.8992` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200, compressed) + RaBitQ(4)` | No | `4,114.0` | `24.06` | `2.94` | `3,133.8` | `2.94` | `ef_search=128` (1T) | `1.062` | `1.656` | `0.9500` | `0.9275` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200, compressed) + RaBitQ(1) → Rerank(f16)` | No | `3,894.4` | `24.64` | `10.38` | `17,460.2` | `3.40`† | `ef64, cand100` (1T) | `0.224` | `0.431` | `0.9500` | `0.4983` |
| `kANNolo 0.19.0` | `HNSW(m=32, efC=200, compressed) + RaBitQ(1) → Rerank(f16)` | No | `3,894.4` | `24.64` | `10.38` | `17,460.2` | `3.40`† | `ef128, cand256` (1T) | `0.472` | `0.616` | `0.9917` | `0.7092` |

#### Methodology & Takeaways
- **Threading & Text Scope:** `kANNolo 0.19.0` (`TusKANNy/kannolo@8757ca3`) was compiled natively (`-C target-cpu=native`, Apple Silicon NEON) and ran `1T` single-query search (`num_threads=1`); `mrl-index` and `FAISS 1.16.0` ran `12T` (with `mrl-index` also decompressing all 100 `FSST` UTF-8 Wikipedia passages per query).
- **\* / † macOS Physical Memory Caveat:** `FAISS HNSW32` (`19.96 GiB` in-RAM graph) and `kANNolo Rerank(f16)` (`10.38 GiB` in-RAM `nbytes`, `17.5 s` cold open) report lower physical resident memory (`10.09 GiB` / `3.40 GiB`) under macOS kernel memory compression and lazy page residency over `Q = 12` queries, whereas `mrl-index` genuinely holds only `0.86 GiB` in RAM (`stage2.bin` stays on NVMe via `ParallelPread`).
- **IVF Dominance:** `mrl-index` beats every compressed IVF baseline (`FAISS IVF-PQ64`, `FAISS IVF-RaBitQ 1b/4b`, `kANNolo IVF-RaBitQ 1b`) on `R@10` (`0.8250` vs. `0.45–0.81`) while returning full UTF-8 passages in `0.86 GiB` RAM (vs. `2.52 GiB` for `FAISS IVF-RaBitQ4` at `1.8×` slower latency).
- **Build Time & Build RAM:** Streaming `mrl-index` builds in **`2.0 min`** at **`3.22 GiB` peak Build RAM** — **`5.0–7.9×` lower Build RAM** than every `FAISS` (`16.0–24.3 GiB`) and `kANNolo` (`24.1–25.6 GiB`) config, and **`8.9–34×` faster** than HNSW builds (`18–69 min`).
- **Honest HNSW Trade-Off:** When the full graph fits in RAM and static read-only vector IDs suffice, `FAISS HNSW32` and `kANNolo HNSW + RaBitQ(4) / Rerank(f16)` achieve sub-millisecond search (`0.22–1.06 ms`, `0.95–0.99 R@10`) at the cost of `18–69 min` builds, `24–26 GiB` Build RAM, `3–17.5 s` cold opens, no live inserts, and no text store.

---

## Core Conviction & Architecture

Most vector engines treat the embedding model, index layout, reranker, and text store as separate silos—forcing `180–191 GiB` of RAM at 61.55M scale (`RefineFlat` / `HNSW32`) or sacrificing recall to `< 0.75 R@10` (`1-bit` IVF).

`mrl-index` locks a single, opinionated vertical stack out of the box with zero opt-in footguns:

1. **Vertical Model Alignment (`google/embeddinggemma-2`, 768-d output, structural rank-512 hidden width):**
   - **Mandatory Zero-Mean Covariance SVD Rotation (`Q_init ∈ O(768)`):** Fitted automatically from the Pass-1 reservoir sample (`OrthogonalRotation::fit_svd_from_sample`) or loaded from `rotation.f32`. Exact inner-product invariance `(Q q)·(Q d) == q·d` across in-domain and unseen zero-shot corpora, with a `0.054 ms` 4-row × 8-lane blocked query GEMV. Unrotated/identity bypasses are gated strictly behind `feature = "ablation"`.
2. **Stage-1 Compact Bitplane Scan (`PaxBlock64` v2, `64 B/vec`):**
   - 64 vectors packed into each 4 KiB page-aligned `PaxBlock64` macro-block: **EDEN-prod** 4-bit prefix (`0..64`), 1-bit **RaBitQ** mid-band (`64..192`), and folded 1-bit tail (`192..768`), scanned with AVX2/NEON Full-Block FastScan.
3. **Auto-Rank Stage-2 NVMe Refine (`Int8` `ParallelPread`, `0 GiB` extra RAM):**
   - Automatically derives `stage2_dims` from the SVD singular-value spectrum (`>= 99.9%` cumulative variance, rounded up to a multiple of `64`):
     - Automatically selects **`512`** (**`516 B/vec`**, **`-33%` disk & NVMe I/O**) on `google/embeddinggemma-2` (rank-512 invariant).
     - Automatically retains **`768`** (**`772 B/vec`**) on full-rank `768-d` models (e.g., `nomic-embed-text-v1.5`).
   - Fetches only the top-`1,024` shortlist rows via parallel `pread` (`Stage2IoMode::ParallelPread`), keeping Stage-2 RAM overhead at **`0 GiB`**.
4. **Native `FSST` Passage Store (`passages.bin`):**
   - Returns byte-exact UTF-8 top-10 full texts in **`0.018–0.023 ms`** (`18–23 µs`), **2.5–30× faster** than SQLite without an external database process.

```
Query (f32[768])
  ─► Q_init GEMV (0.054 ms)
  ─► IVF / o-means centroid routing + PaxBlock64 v2 scan (64 B/vec RAM) ─► shortlist (1,024)
  ─► Auto-rank Int8 ParallelPread Stage-2 refine (516 B/vec NVMe, 0 GiB RAM) ─► top-10
  ─► Native FSST passages.bin O(1) fetch (0.018 ms) ─► top-10 UTF-8 passages
```

---

## Quick Start (Zero-Config `MrlDatabase`)

`MrlDatabase` wraps the full locked production stack (`Q_init` SVD + IVF + `PaxBlock64` v2 + auto-rank `Int8` Stage-2 `ParallelPread` + `FSST` passages + WAL delta) in one zero-config Rust API—and supports plugging in any custom encoder via `VectorEmbedder` (`EmbedInput::{Text, ImageBytes, AudioPcm, VideoFrame, Custom}`).

```rust
use mrl_index::{MrlDatabase, SearchOpts};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (n, dims) = (256, 768);
    let vecs: Vec<f32> = (0..n * dims)
        .map(|i| (((i * 2654435761) % 1000) as f32 / 500.0) - 1.0)
        .collect();
    let texts: Vec<String> = (0..n).map(|i| format!("Doc #{i}: local-first MRL retrieval")).collect();

    // 1. Build (auto-fits SVD Q_init, EDEN prefix, IVF, auto-rank Int8 Stage-2 & FSST)
    let mut db = MrlDatabase::build_from_slice("./my-index", &vecs, n, dims, Some(&texts), None)?;

    // 2. Search with text return & optional temporal/source filters
    let res = db.search(&vecs[7 * dims..8 * dims], SearchOpts::default())?;
    println!("top hit: id={} score={:.4} text={:?}", res.hits[0].id, res.hits[0].score, res.hits[0].text);

    // 3. Live WAL insert, soft-delete, compact, and stage-ceiling diagnostics
    let new_id = db.add(&vecs[..dims], Some("Fresh live doc"), 1000, 0)?;
    let _diag = db.explain_search(&vecs[..dims], SearchOpts::default(), None)?;
    db.delete(new_id)?;
    db.compact()?;
    Ok(())
}
```

Run the included Rust examples directly:

```bash
cargo run --release --example quickstart
cargo run --release --example streaming_build
cargo run --release --example custom_embedder
```

### Python Quickstart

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

idx = MrlIndex.build("./my_index", vecs, texts=texts)  # auto-fits SVD + Int8 + FSST
ids, scores, hits = idx.search(vecs[7], k=3)
diag = idx.explain_search(vecs[7], k=3)                # per-stage µs timings & ceilings
idx.delete(7)
idx.compact()
```

### CLI

```bash
cargo build --release --features cli
./target/release/mrl-index demo --docs 2048
./target/release/mrl-index bench --blocks 2048
```

---

## Canonical Benchmarks

All results below use **canonical `k-recall@k`** (`truth[:k]`, deduplicated; `self_hit_filtered = false` for held-out queries in Tables 1 & 4, `self_hit_filtered = true` for in-corpus queries in Tables 2–3), clean-process Query RAM (`RSS_after_load_and_warmup - RSS_before_load`), and strictly separated hardware tables. Note: large cloud VM runs (Tables 2 & 4b, `kANNolo` Xeon note, and the `Q = 6,980` full MS MARCO `Q_init` rows in Table 1) were recorded on external hardware and their raw artifacts are excluded from git per `AGENTS.md` §3.

### Table 1 — 1M MS MARCO End-to-End (Vector Search + Full UTF-8 Text Return)

> **Hardware:** Apple M3 Pro (`12` vCPUs, ARM64 NEON, `36.0 GiB` RAM, macOS) · **Dataset:** `BeIR/msmarco` (`google/embeddinggemma-2`, `N = 1,000,000`, `d = 768`, `Q = 1,000` for FAISS & raw 768-d baseline; `Q = 6,980` full dev set for `Q_init + Int8 512-d` rows; `nlist = 1024`, `nprobe = 128`, `self_hit_filtered = false`) · **Text Parity:** **100% byte-exact (`10,000 / 10,000` top-10 passages)**. `Text Fetch (ms)` and `Query RAM` are measured at `12T`.

| System | Config (Vector + Text Store) | `R@10` | `R@100` | `1T` E2E (ms) | `12T` E2E (ms) | `12T` QPS | Text Fetch (ms) | Query RAM (MiB) | Disk (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mrl-index` (default)** | **`Pax v2 + Q_init + Int8 512-d (516 B/vec, ParallelPread)` + `FSST`** | **`0.9467`** | **`0.8755`** | — | **`2.385`** | **`419.3`** | **`0.018`** | **`~123`** | `~790` |
| **`mrl-index` (warm)** | **`Pax v2 + Q_init + Int8 512-d (516 B/vec, MmapPrefault)` + `FSST`** | **`0.9467`** | **`0.8755`** | — | **`1.604`** | **`623.4`** | **`0.018`** | `~615` | `~790` |
| `mrl-index` (raw 768-d) | `Pax v2 + Int8 768-d (cold_pread)` + `FSST` | `0.9131` | `0.7274` | `6.151` | `2.334` | `428.4` | `0.018` | `123.1` | `1,033.7` |
| `FAISS 1.16.0` | `IVF-RaBitQ (1b)` + `SQLite` | `0.7416` | `0.7112` | `4.068` | `3.416` | `292.7` | `0.050` | `136.0` | `460.5` |
| `FAISS 1.16.0` | `IVF-RaBitQ (1b)` + `Zstd-mmap` | `0.7416` | `0.7112` | `3.818` | `3.393` | `294.7` | `0.027` | `136.0` | `271.3` |
| `FAISS 1.16.0` | `IVF-RaBitQ + RefineFlat (k=1024)` + `SQLite` | `0.9613` | `0.9388` | `4.166` | `4.031` | `248.1` | `0.058` | `3,065.7` | `3,390.2` |
| `FAISS 1.16.0` | `IVF-RaBitQ + RefineFlat (k=1024)` + `Zstd-mmap` | `0.9613` | `0.9388` | `4.025` | `4.003` | `249.8` | `0.030` | `3,065.7` | `3,201.0` |
| `FAISS 1.16.0` | `IVF-SQ8` + `SQLite` | `0.9574` | `0.9383` | `11.666` | `11.604` | `86.2` | `0.081` | `772.0` | `1,093.8` |
| `FAISS 1.16.0` | `IVF-SQ8` + `Zstd-mmap` | `0.9574` | `0.9383` | `11.618` | `11.560` | `86.5` | `0.038` | `772.0` | `904.6` |
| `FAISS 1.16.0` | `HNSW32 (f32, efS=128)` + `SQLite` | `0.9737` | `0.9143` | `0.822` | `0.771` | `1,297.0` | `0.052` | `3,206.8` | `3,539.9` |
| `FAISS 1.16.0` | `HNSW32 (f32, efS=128)` + `Zstd-mmap` | `0.9737` | `0.9143` | `0.773` | `0.747` | `1,338.7` | `0.028` | `3,206.8` | `3,350.7` |

- **Rotation overhead (`Q_init`):** `0.054 ms` (`54 µs`) per query (`rotate_batch` ingests 1M × 768 in `1.61 s`).
- **1M `kANNolo 0.19.0` Note (4 vCPU Xeon AVX2 — separate platform):** Fast in-memory at 1M scale (`1.09–1.58 ms` `1T`, `0.909–0.952` `R@10` in `1.5 GiB` RAM), but static (no live inserts/TTFQ) and hits **`OOM-B`** at 61.55M scale (see Table 2).

---

### Table 2 — 61.55M `USearchWiki` Feasibility & Scale Frontier (Zero-Swap Cloud VM)

> **Hardware:** `4` vCPU Xeon AVX2 · **`15.6 GiB` RAM (zero swap)** · **Dataset:** `unum-cloud/USearchWiki` (`nomic-embed-text-v1.5`, `N = 61,550,610`, `d = 768`, `Q = 1,000`, `nlist = 16,384`, `nprobe = 64`).

| System | Config | Status | `R@10` | Latency | QPS | Query RAM | Peak Build RAM / Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`mrl-index`** | **`Pax v2 + Int8 ParallelPread (np64, sl1024→256, 4T)`** | **OK** | **`0.858`** | **`7.79 ms`** | **`128`** | **`~4.0 GiB`** | **`0.62 GiB` peak Build RAM** · `TTFQ p50 = 8.0 ms / p99 = 20.1 ms` |
| `mrl-index` | `Pax v2 + Full4Bit (4T)` | **OK** | `0.658` | `20.8 ms` | `48` | `~4.0 GiB` | Superseded by default `Int8` (`+20.0 pts R@10`, `2.7×` faster) |
| `FAISS 1.16.0` | `IVF-RaBitQ (1b)` (no rerank) | **OK** | `0.6617` | `84.7 ms` (`1T`) / `26.0 ms` (`4T`) | `38.5` (`4T`) | `~6.7 GiB` | No exact rerank fits in 15.6 GiB |
| `FAISS 1.16.0` | `RefineFlat (f32)` / `HNSW32 (f32)` | **`OOM-B / OOM-L`** | — | — | — | `183–191 GiB` req | Exceeds 15.6 GiB VM by `>11×` |
| `kANNolo 0.19.0` | `IVF-RaBitQ + Rerank(f16)` / `HNSW` | **`OOM-B / OOM-L`** | — | — | — | `~90–176 GiB` req | `~176 GiB` f32 build / `~90 GiB` f16 rerank; static (no live TTFQ) |

---

### Table 3 — 61.55M `USearchWiki` on Consumer Laptop (Apple M3 Pro, 36 GiB RAM)

> **Hardware:** Apple M3 Pro (`12` vCPUs, `36.0 GiB` RAM, macOS) · **Dataset:** `unum-cloud/USearchWiki` (`N = 61,550,610`, `d = 768`, `Q = 1,000`, `nlist = 16,384`, `nprobe = 64`).

| System | Config (`nlist = 16,384`, `np64`) | Status | `R@10` | `12T` Mean (ms) | `12T` QPS | Query RAM | Build Time |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`mrl-index`** | **`Int8 ParallelPread (sl1024)`** | **OK** | **`0.8564`** | **`3.76 ms`** | **`266.1`** | **`3.90 GiB`** | **`18.0 min`** |
| **`mrl-index`** | **`Int8 ParallelPread (sl2048)`** | **OK** | **`0.8902`** | **`7.90 ms`** | **`126.6`** | **`3.90 GiB`** | **`18.0 min`** |
| `FAISS 1.16.0` | `IVF-RaBitQ (1b)` (no rerank) | **OK** | `0.7416` | `9.99 ms` | `100.1` | `6.66 GiB` | `32.3 min` |
| `FAISS 1.16.0` | `IVF-PQ64` (no rerank) | **OK** | `0.3572` | `5.98 ms` | `167.3` | `4.35 GiB` | `42.1 min` |
| `FAISS 1.16.0` | `IVF-SQ8` | **`OOM-B / OOM-L`** | — | — | — | `44.5 GiB` req | Exceeds 36 GiB laptop |
| `FAISS 1.16.0` | `IVF-RaBitQ + RefineFlat (f32)` | **`OOM-B / OOM-L`** | — | — | — | `183.0 GiB` req | Exceeds 36 GiB laptop |
| `FAISS 1.16.0` | `HNSW32 (f32)` | **`OOM-B / OOM-L`** | — | — | — | `191.2 GiB` req | Exceeds 36 GiB laptop |

---

### Table 4 — 37M `FineWeb-Edu` (`google/embeddinggemma-2`, Auto-Rank `stage2_dims = 512`)

> **Dataset:** `astr010/fineweb-edu-100m-embeddinggemma2` (`google/embeddinggemma-2`, `N = 37,000,000`, `d = 768`, `Q = 1,000` held-out queries, `nlist = 8,192`, auto-rank `stage2_dims = 512` / `516 B/vec`).

#### 4a. Consumer Laptop — Apple M3 Pro (`12T` / `36.0 GiB` RAM, macOS)

> **Build:** `9.7 min` (`5.66 GiB` peak Build RAM) · **Query RAM (`ParallelPread`):** `3.00 GiB`

| Config (`nlist = 8,192`, `sl = 1024`) | Stage-2 I/O | `R@10` | `12T` Mean (ms) | `12T` QPS | Query RAM | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`mrl-index` (`np64`, default)** | **`ParallelPread`** | **`0.9524`** | **`12.43 ms`** | **`80.5`** | **`3.00 GiB`** | `0 GiB` extra Stage-2 RAM |
| **`mrl-index` (`np128`)** | **`ParallelPread`** | **`0.9575`** | **`14.67 ms`** | **`68.2`** | **`3.00 GiB`** | High-recall disk-backed |
| `mrl-index` (`np128`, warm) | `MmapPrefault` | `0.9573` | **`4.61 ms`** | **`217.0`** | `16.98 GiB` | `p99 = 5.88 ms` |

#### 4b. Zero-Swap Cloud VM — `4` vCPU Xeon AVX2 (`4T` / `15.6 GiB` RAM, Linux)

> **Build:** `9.7 min` (`7.43 GiB` peak Build RAM) · **Query RAM (`ParallelPread`):** **`2.40 GiB`**

| Config (`nlist = 8,192`, `sl = 1024`) | Stage-2 I/O | `R@10` | Cold Mean (ms) | Steady Mean (ms) | Steady `4T` QPS | Query RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`mrl-index` (`np64`, default)** | **`ParallelPread`** | **`0.9486`** | `8.84 ms` | **`1.64 ms`** | **`609`** | **`2.40 GiB`** |
| **`mrl-index` (`np128`)** | **`ParallelPread`** | **`0.9559`** | `3.42 ms` | **`2.37 ms`** | **`423`** | **`2.40 GiB`** |

---

## On-Disk Layout

### `LiveIvfIndex` / Python `MrlIndex` (Production IVF + Stage-2 Stack)

| Path | Role |
| :--- | :--- |
| `config.json` | Persisted `EngineConfig` (`MrlIndex.build` / `MrlIndex.open`) |
| `rotation.f32` / `rotation.json` | Mandatory orthogonal SVD matrix `Q ∈ O(d)` + auto-rank `recommended_stage2_dims` |
| `eden_prefix.json` | EDEN-prod prefix mean / seed / bit-depth |
| `blocks.bin` / `ivf.json` | Contiguous 4 KiB `PaxBlock64` v2 slabs (`64 B/vec`) + IVF / o-means centroids |
| `stage2.bin` | Auto-rank `Int8` Stage-2 codes (`516 B/vec` @ 512-d, `772 B/vec` @ 768-d) |
| `delta/delta.wal` | Append-only WAL for `<10 ms` TTFQ live inserts and durable tombstones |
| `passages/` (`passages.bin`, `.idx`, `fsst.table`, `manifest.json`) | Native `FSST`-compressed UTF-8 passages + O(1) offset table (when texts are stored) |

### Flat `IndexEngine` (`mrl-index` CLI / Unified Gemma-2 Text Rerank)

| Path | Role |
| :--- | :--- |
| `manifest.json` | `EngineConfig`, segment bookkeeping, and preserved `PassageManifest` codec metadata |
| `eden_prefix.json` | EDEN-prod prefix mean / seed / bit-depth |
| `segments/000001.pax` | Flat 4 KiB `PaxBlock64` v2 macro-block slab |
| `passages.bin` / `passages.idx` | Length-prefixed passages + optional `u16`/`u32` token spans |

---

## Explicit Overrides, Linux Cold/NVMe Profile & Ablations

Production builds (`default = []`) lock `Stage2IoMode::ParallelPread` as the portable default (lowest warm working-set Stage-2 p50 latency across macOS and Linux).

### Linux Cold / NVMe Profile (`Stage2IoMode::IoUring` + Lookahead)

For cold NVMe / tiny-RAM Linux deployments where `stage2.bin` does not fit in page cache, opt in via `EngineConfig::linux_cold_nvme_profile()` (or `cfg.stage2_io_mode = Stage2IoMode::IoUring`) paired with `LiveIvfIndex::query_vector_lookahead`:

| Regime / Metric (6.41M EnWiki, Linux) | Winner | Observed | Guidance |
| :--- | :--- | :--- | :--- |
| **Cold Max QPS** (NVMe-bound) | **`IoUring` + lookahead** | `330` vs `118` QPS (`2.8×`) | Use `EngineConfig::linux_cold_nvme_profile()` + `query_vector_lookahead` |
| **Warm Stage-2 p50** (~13–15% residency) | **`ParallelPread` (default)** | `0.46 ms` vs `1.15 ms` | Keep default `ParallelPread` for steady laptop / working-set latency |
| **Warm Max QPS** (~13–15% residency) | **`IoUring`** | `1,362` QPS | High-concurrency Linux throughput (trade-off vs. single-query p50) |

*(Cold and warm reflect OS page-cache residency, not separate index formats; on non-Linux hosts `Stage2IoMode::IoUring` automatically falls back to `ParallelPread`.)*

Explicit overrides remain available on `EngineConfig` (`Stage2QuantMode::Full4Bit`/`Residual4Bit`/`Residual2Bit`, `Stage2Bits::Bit2`/`Bit4`/`Bit8`, `Stage2IoMode::Mmap`/`MmapPrefault`/`IoUring`/`Auto`, `PassageCompression::ZstdDict`/`None`), alongside `Stage2Fp16Store` for raw-`f16` `ParallelPread` reranking. Research ablations (`MidCodec::EdenB1`, `StrataDepth::L0Only`, and unrotated identity bypasses) require `--features ablation`.

## Docs

| Doc | Topic |
| :--- | :--- |
| [`docs/OVERVIEW.md`](docs/OVERVIEW.md) | Architecture overview |
| [`docs/ON_DISK_FORMAT.md`](docs/ON_DISK_FORMAT.md) | Byte-level on-disk layout & crash-recovery spec |
| [`docs/PRIMITIVES_AND_COMPOSITION.md`](docs/PRIMITIVES_AND_COMPOSITION.md) | Scan stages & pipeline composition |
| [`benchmarks/SKILL.md`](benchmarks/SKILL.md) | Canonical benchmarking playbook & metric definitions |
