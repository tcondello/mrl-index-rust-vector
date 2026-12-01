---
name: mrl-index-benchmarking
description: Canonical benchmarking playbook, metric definitions, hardware/threading controls, and reporting schema for mrl-index and external ANN baselines (FAISS, kANNolo) across MS MARCO 1M and USearchWiki 61.55M. Use whenever building indexes, running retrieval/throughput benchmarks, comparing engines, or publishing numbers for papers/PRs.
---

# `mrl-index` Canonical Benchmarking Playbook

Every human and agent running benchmarks across local machines, remote VMs, or cloud runners **must** follow this playbook so all accuracy, latency, memory, and build-time numbers are 100% apples-to-apples and defensible for publication.

---

## 1. Non-Negotiable Rules (Anti-Footgun Checklist)

1. **Same queries & ground truth everywhere:** Every engine compared in a table must run on the exact same `queries.f32`, `queries_gt.i32`, and (for in-corpus queries) `query_ids.u64` files. Never compare a 1,000-query subset against a 6,980-query full set in the same row without labeling `Q`.
2. **Never commit benchmark artifacts:** Never `git add` or commit `bench_data/`, `bench_indexes/`, `bench_results/`, or raw `.bin`/`.f16`/`.pax` files.
3. **Always build native SIMD:** Both `mrl-index` and `kANNolo` must be built with `RUSTFLAGS="-C target-cpu=native"` (never benchmark a baseline-SIMD prebuilt wheel against a native binary).
4. **Always compare like-for-like stages:** Compare 1st-stage vs 1st-stage AND two-stage (reranked) vs two-stage. Never compare a 64 B/vec 1st-stage index against a 3,072 B/vec `f32` rerank index without showing **both** RAM footprint and stage breakdown.
5. **Pin threads explicitly:** Every latency/QPS number must state exact thread count (`1T` or `NT`) and parallelism mode (`intra-query` vs `inter-query`). Never extrapolate 1T QPS × cores.
6. **Log hardware & git SHA in every report:** Every JSON/Markdown output must record `git_sha`, `cpu_model`, `vcpus`, `ram_gib`, `simd_flags` (`AVX2/FMA/F16C/AVX512/NEON`), `dataset`, `N`, `d`, `Q`, `threads`, and `io_mode`.

---

## 2. Canonical Metric Definitions

### 2.1 Accuracy (`R@10`, `R@100`)

Use standard ANN **`k-recall@k`**:

$$\text{R@}k = \frac{1}{Q} \sum_{q=1}^{Q} \frac{|\text{pred}_{\text{clean}}^{(q)}[:k] \cap \text{truth}_{\text{clean}}^{(q)}[:k]|}{\min(k, |\text{truth}_{\text{clean}}^{(q)}[:k]|)}$$

- **Strict `truth[:k]`:** `R@10` **must** intersect `pred[:10]` with **`truth[:10]`** (NOT `truth[:100]`).
- **Deduplication:** Both `pred` and `truth` must be deduplicated before slicing `[:k]`.
- **Self-hit rule (in-corpus queries like USearchWiki):** When queries are sampled from the indexed corpus, filter `self_id` out of **both** `truth` and `pred` *before* taking `[:k]` (request `k + 1` results from the engine or filter `self_id` out of the reranked shortlist before slicing `[:k]`). If `self_id` is removed from `truth` but left in `pred`, `R@10` is artificially capped at `0.90`.
- **Held-out queries (MS MARCO):** Queries are disjoint from the corpus; no self-hit filtering applies.
- **Stage-2 funnel rule:** Whenever reporting `R@100`, `stage2_top_k` (funnel) **must** be `>= 100` (recommended: `128` or `256`) and explicitly documented as `sl -> funnel` (e.g., `sl1024->256`).

### 2.2 Latency & Throughput

- **`total_ms` (primary latency metric):** Measured with a **single outer wall-clock timer per query** from raw `f32` query vector in to final top-`k` global IDs out:
  $$\text{total\_ms} = t_{\text{plan}} + t_{\text{centroid}} + t_{\text{scan}} + t_{\text{remap}} + t_{\text{stage2}}$$
- **Sub-stage diagnostic timers:** Report `plan_ms`, `centroid_ms`, `scan_ms`, and `stage2_ms` separately alongside `total_ms`. Never present `scan_ms` alone as end-to-end query latency.
- **Statistics:** Report **`mean_ms`**, **`p50_ms`**, and **`p99_ms`** across all $Q$ measured queries.
- **QPS:**
  - `1T`: `QPS = 1000.0 / mean_total_ms` (equivalently `Q / total_wall_s`).
  - `MT`: Always measure actual wall-clock throughput (`Q / total_wall_s`) and specify whether parallelism is **intra-query** (1 query across `N` threads) or **inter-query** (`N` concurrent queries).
- **Warmup & I/O Cache State:**
  - **Warm (`warm` / `MmapPrefault`):** Run at least **50 unmeasured warmup queries** before starting timers.
  - **Cold I/O (`cold_pread` / `ParallelPread`):** Explicitly label as `cold_pread` and record whether OS page cache was dropped (`echo 3 > /proc/sys/vm/drop_caches`) or simply un-prefaulted `pread`.

### 2.3 Thread Pinning (Strict 1T vs MT)

For all **1T** runs, enforce **all** of the following before loading/querying:

```bash
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

In Python (`FAISS` / `kANNolo`), also call `faiss.omp_set_num_threads(1)` and execute a single-threaded query loop.

### 2.4 Memory & Disk Footprint (Three-Number Accounting)

Use **binary units (`MiB` / `GiB`, `1 MiB = 1,048,576 B`)** consistently across all engines, plus exact **`B/vec = bytes / N`**. Always report all three numbers separately so RAM, disk, and build memory are never conflated:

| Metric | Exact Definition | What to Exclude |
| :--- | :--- | :--- |
| **Disk Size (`disk_mib`, `disk_b_vec`)** | Sum of persisted index files needed to serve queries (e.g. `blocks.pax + ivf_meta + stage2.bin` for `mrl-index`; `.index` file for FAISS/kANNolo). | Raw `corpus.f16` / `embeddings.bin`, eval `queries.*`, ground truth. |
| **Query RAM (`ram_mib`, `ram_b_vec`)** | `RSS_after_load_and_warmup - RSS_before_load` in a **clean query-only process** (loaded from disk, not leftover from build). | Build-time temporary buffers, raw corpus copies, Python startup RSS. |
| **Peak Build RSS (`peak_build_rss_gib`)** | Process high-water mark (`VmHWM` on Linux / `ru_maxrss` on macOS) across the entire index build. | Network download process if run separately. |

> **Why clean-process Query RAM matters:** Measuring RSS right after wrapping `FAISS IndexRefineFlat` in the same process that built it double-counts the base index + `f32` copy (e.g., reporting `6.2 GiB` for a `3.0 GiB` index). Always save the index, exit, and measure Query RAM in a fresh load-and-query process.

### 2.5 Build Time (`build_s`)

- Measure wall-clock seconds for **index construction only** (`train/fit + assign + encode/pack + stage2_encode`) reading from local disk (`corpus.f16` or `embeddings.bin`).
- **Exclude** network download time from HuggingFace.
- Always record the **build thread count** (e.g., `build_threads=4` or `16`).
- Never report a cached load time (`—`) as build time; if loaded from cache, mark `build_s` as `cached` and reference the original build run.

---

## 3. Canonical Datasets

| Dataset | Repo / Source | $N$ | $d$ | Input dtype | Queries ($Q$) | Self-hit filter? | Full disk budget (corpus + v2 index + Stage-2) |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: | :---: |
| **MS MARCO 1M** | `astr010/msmarco-gemma2-1m` (`google/embeddinggemma-2`) | `1,000,000` | `768` | `f32` | `1,000` (fast) / `6,980` (full) | No (held-out) | ~3.5 GiB |
| **USearchWiki 61.55M** | `unum-cloud/USearchWiki` (`nomic-embed-text-v1.5`) | `61,550,000` | `768` | `f16` | `1,000` | **Yes** (in-corpus) | ~125 GiB (`corpus.f16` ~89 GiB + Pax ~3.7 GiB + Stage-2 ~21 GiB) |

> **Do not slice USearchWiki for recall comparisons:** USearchWiki ground-truth neighbor IDs span the full 61.55M corpus. Slicing to 10M/20M invalidates recall accuracy and should only be used for build/smoke testing.

---

## 4. Standard Engine Configurations

### 4.0 Locked headline: `mrl-default` (pub-compare)

mrl-index is highly configurable. **When comparing against FAISS / kANNolo / other vector DBs, the single default under test is `mrl-default`.** All other cells are ablations or sensitivity sweeps and must be labeled as such.

| Knob | `mrl-default` value | Why |
| :--- | :--- | :--- |
| Index layout | PaxBlock64 **v2 FastScan** + **Residual4Bit** Stage-2 | Production two-stage path |
| Prefix / strata | EDEN-prod @64-d / `full_64b` | Best Stage-1 quality in-tree |
| `nprobe` | **128** | Best accuracy vs np64 on 61M with small latency cost |
| `shortlist` | **1024** | Feed Stage-2 enough candidates |
| `funnel` (`stage2_top_k`) | **256** | ≥100 so R@100 is valid; better R@100 than 128 |
| Stage-2 bits | **4** | Residual4Bit |
| I/O (headline) | **warm `MmapPrefault`** | Steady-state query path |
| Threads | **1T** (`RAYON/OMP/…=1`) | Apples-to-apples latency |
| Metric | Canonical `k-recall@k` (§2.1) | No `truth[:100]` inflation |

**Scale only changes `nlist`:**

| Dataset | `nlist` | Clustering |
| :--- | ---: | :--- |
| MS MARCO 1M | 1024 | e-means |
| USearchWiki 61.55M | 16384 | o-means |

**Source of truth:** `src/bench_profile.rs` (`MRL_DEFAULT`, `MRL_DEFAULT_1M`) and `benchmarking/default_profile.json`.  
**Not the same as** `EngineConfig::default()` (product runtime: no IVF, Stage-2 off, `shortlist=256`).

**Allowed companion rows in the same table (must keep `id`):**

| id | Difference from `mrl-default` |
| :--- | :--- |
| `mrl-default-cold` | `ParallelPread` cold I/O |
| `mrl-default-np64` | `nprobe=64` sensitivity |
| `mrl-stage1` | Stage-2 off (ablation; **not** the DB-compare claim) |

### 4.1 Index layout notes
- **Layout:** `PaxBlock64` v2 (`4,096 B` / `64 B/vec`, `BLOCK_FLAG_V2_FASTSCAN`) + `Residual4Bit` Stage-2 (`386 B/vec`).
- **Architecture note:** `scan_block_v2_avx2` targets x86_64 (`AVX2 + FMA + F16C`). On ARM64 (Apple Silicon), it currently runs the portable `scan_block_v2_scalar` fallback — always note the active kernel (`avx2` vs `scalar`) in the report.

### External Baselines (`FAISS`, `kANNolo`)
- **1st-stage (compressed, low-RAM):**
  - `FAISS IVF-RaBitQ (1b)` (no rerank)
  - `FAISS IVF-PQ64` / `IVF-PQ64x4fs` (no rerank)
  - `kANNolo IVF-RaBitQ-1b` (no rerank, native Rust build)
- **Two-stage (reranked) & RAM-heavy upper bounds:**
  - `FAISS IVF-RaBitQ (1b) + RefineFlat` (`k_cand ∈ {256, 1024}`)
  - `FAISS IVF-PQ64 + RefineFlat` (`k_cand ∈ {256, 1024}`)
  - `FAISS HNSW32 (f32)`
  - `kANNolo IVF-RaBitQ-1b + Rerank(f16)` (`k_cand ∈ {256, 1024}`)
  - `kANNolo HNSW-RaBitQ-1b + Rerank(f16)` (`k_cand=256`)
- If an external baseline OOMs on a machine's RAM budget, record **`OOM (>X GiB)`** explicitly in the table rather than omitting the row.

---

## 5. Known Harness Pitfalls to Verify Before Publishing

Before quoting numbers from any runner (especially external scripts or older branches), verify these four items:

1. **`recall_at_k` (`k-recall@k` + symmetric `self_id`):** Verify `truth` is sliced with `.take(k)` (NOT `.take(100)`) and `self_id` is filtered out of **both** `pred` and `truth` before `.take(k)` (fixed in `src/usearchwiki_e2e.rs` and covered by unit tests).
2. **Outer `total_ms` timer:** Verify `mean_total_ms` uses a single outer timer covering `plan + centroid + scan + remap + stage2`, alongside `p50_total_ms`, `p99_total_ms`, and `qps` (fixed in `src/usearchwiki_e2e.rs`).
3. **MS MARCO query count (`1,000` vs `6,980`):** The first 1,000 MS MARCO queries score ~`0.922–0.923 R@10`, while all 6,980 queries score ~`0.941–0.942 R@10`. Always compare identical `Q`.
4. **FAISS `RefineFlat` RSS:** Measure Query RAM in a fresh load process (not immediately after wrapping an in-memory build index).

---

## 6. Standard Runbooks

### 6.1 MS MARCO 1M (`mrl-index`)

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin mrl-index

# 1T (full 6,980 queries or --queries 1000)
# mrl-default @ 1M (see benchmarking/default_profile.json)
RAYON_NUM_THREADS=1 ./target/release/mrl-index bench-retrieval \
  --label mrl-default \
  --data bench_data/msmarco_gemma2_1m_bin \
  --queries 6980 \
  --shortlist 1024 \
  --strata full_64b \
  --ivf-nlist 1024 \
  --ivf-nprobe 128 \
  --ivf-index-dir bench_indexes/ivf_768d_v2_fastscan \
  --stage2-rerank \
  --stage2-top-k 256 \
  --stage2-bits 4 \
  --out bench_results/msmarco_1m_mrl_default_1t.json

# Multi-thread (all cores) — same knobs, label threads=MT
./target/release/mrl-index bench-retrieval \
  --label mrl-default-mt \
  --data bench_data/msmarco_gemma2_1m_bin \
  --queries 6980 \
  --shortlist 1024 \
  --strata full_64b \
  --ivf-nlist 1024 \
  --ivf-nprobe 128 \
  --ivf-index-dir bench_indexes/ivf_768d_v2_fastscan \
  --stage2-rerank \
  --stage2-top-k 256 \
  --stage2-bits 4 \
  --out bench_results/msmarco_1m_mrl_default_mt.json
```

### 6.2 USearchWiki 61.55M (`mrl-index`)

```bash
pip install huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1

RUSTFLAGS="-C target-cpu=native" cargo build --release --example omeans_usearchwiki_e2e

# 1. Build (pass --resume-corpus if corpus.f16 already exists)
./target/release/examples/omeans_usearchwiki_e2e \
  --build \
  --no-legacy-queries \
  --data-dir bench_data/usearchwiki \
  --index-dir bench_indexes/usearchwiki_e2e_v2

# 2. Query benchmark — 1T
RAYON_NUM_THREADS=1 ./target/release/examples/omeans_usearchwiki_e2e \
  --bench \
  --index-dir bench_indexes/usearchwiki_e2e_v2
cp bench_indexes/usearchwiki_e2e_v2/bench_report.json \
   bench_indexes/usearchwiki_e2e_v2/bench_report_1t.json

# 3. Query benchmark — MT + TTFQ
./target/release/examples/omeans_usearchwiki_e2e \
  --bench \
  --ttfq \
  --index-dir bench_indexes/usearchwiki_e2e_v2
```

---

## 7. Required Reporting Format

### 7.1 Required JSON Metadata Block
Every saved JSON result should include (or be accompanied by):

```json
{
  "meta": {
    "git_sha": "4efd523",
    "dataset": "usearchwiki-61.55m",
    "n_vectors": 61550000,
    "dims": 768,
    "n_queries": 1000,
    "self_hit_filtered": true,
    "recall_def": "k-recall@k (truth[:k], deduped)",
    "cpu_model": "Intel Xeon @ 2.30GHz",
    "vcpus": 4,
    "ram_gib": 15.6,
    "simd_flags": ["avx2", "fma", "f16c"],
    "query_threads": 1,
    "parallel_mode": "1T",
    "build_threads": 4
  }
}
```

### 7.2 Standard Markdown Comparison Table

Always include the hardware header above the table and keep columns identical across machines:

> **Hardware:** `<vCPUs> vCPUs (<CPU model>, <SIMD>) · <RAM> GiB RAM`  
> **Dataset:** `<dataset> (N=<N>, d=<d>, Q=<Q>, recall=k-recall@k, self_hit_filtered=<true/false>)`  
> **Commit:** `<git_sha>` · **Threads:** `<1T / NT intra-query>`

| System | Config | Query RAM (MiB) | Disk (MiB) | B/vec (RAM / Disk) | Peak Build RSS (GiB) | Build (s) | R@10 | R@100 | `scan_ms` | `stage2_ms` | Total Mean (ms) | p99 (ms) | QPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mrl-index` | `v2 PaxBlock64` (1st-stage, `np128, sl1024`) | | | | | | | | | — | | | |
| `mrl-index` | `v2 PaxBlock64 + Residual4Bit` (`np128, sl1024->256`, warm) | | | | | | | | | | | | |
| `mrl-index` | `v2 PaxBlock64 + Residual4Bit` (`np128, sl1024->256`, `cold_pread`) | | | | | | | | | | | | |
| `FAISS` | `IVF-RaBitQ (1b)` (no rerank) | | | | | | | | | — | | | |
| `FAISS` | `IVF-RaBitQ (1b) + RefineFlat` (`k=1024`) | | | | | | | | | | | | |
| `kANNolo` | `IVF-RaBitQ-1b + Rerank(f16)` (`k=1024`) | | | | | | | | | | | | |
