# Changelog

All notable changes to `mrl-index` are documented in this file.

## [0.4.0] - 2026-12-24

### Added
- **Unified `MrlDatabase` Facade & `VectorEmbedder` Trait (`src/db.rs`):** Single ergonomic Rust API combining `LiveIvfIndex`, optional `FSST` `PassageStore`, and pluggable modality-agnostic embedders (`EmbedInput::{Text, ImageBytes, AudioPcm, VideoFrame, Custom}`).
- **Non-Blocking Background Compaction (`ConcurrentMrlDatabase` in `src/db.rs`):** Opt-in `parking_lot::RwLock`-backed concurrent wrapper with a background compaction worker so live `add()` / `add_batch()` / `add_input()` inserts return immediately without blocking on IVF compaction.
- **4 KiB Page-Aligned Stage-2 `v3` (`src/stage2.rs`):** Opt-in `STAGE2_VERSION_V3 = 3` (`4096`-byte header + power-of-two row stride, e.g., `508-d` `Int8` = exact `512 B/vec`, 8 vecs per 4 KiB page, `0.00%` split-page reads) with full backward compatibility for `v1`/`v2` files.
- **Multimodal & Cold-Start Primitives (`src/block.rs`, `src/passage.rs`, `src/rotation.rs`, `src/live_ivf.rs`):** Added `source::{IMAGE, AUDIO, VIDEO}` modality flags, `PassageStore::open_or_init_fsst()` / `sync_all()`, deterministic `OrthogonalRotation::cold_start_orthogonal()` / `fit_or_cold_start()`, row-ID predicate filtering (`query_vector_scored_with_predicate`, `query_prerotated_scored_with_predicate`), `DeltaBuffer::sync_wal()`, and pre-compaction bootstrap exact-FP32 delta rescoring.
- **Stage-Boundary Telemetry (`QueryDiagnostics`, `StageCeiling`, `explain_search`):** Serializable diagnostics reporting probed IVF clusters, blocks scanned, microsecond per-stage timings, `cluster_cov@k`, `shortlist_cov@k`, `recall@k`, `stage2_retention@k`, and bottleneck classification.
- **Omnidirectional Filtering (`BlockFilter`):** Active block-level `source_mask` and temporal `[time_lo, time_hi]` pruning across `LiveIvfIndex`, `IvfIndex`, `PaxBlock64`, and `RingBuffer`.
- **Feature-Gated Embedders (`--features embed-gemma`):** `Gemma2Embedder` moved behind an opt-in feature flag (included in `cli`) and implements `VectorEmbedder`.
- **Opt-In Per-Frame WAL Durability:** `EngineConfig::wal_sync_all` for strict `fsync` per WAL append/tombstone frame.
- **Python API Parity:** Exposed `delete()`, `compact()`, `time_lo`/`time_hi`/`source_mask` filters, and `explain_search()` in `mrl_index.MrlIndex`.
- **CI & Release Automation:** Added Python pytest CI job, macOS ARM64 (NEON) CI job, and tag-triggered PyPI (`maturin-action`) + `crates.io` release workflow.
- **Runnable Examples & Docs:** Added `examples/quickstart.rs`, `examples/streaming_build.rs`, `examples/custom_embedder.rs`, `CONTRIBUTING.md`, and `CHANGELOG.md`.

### Performance
- **Zero-Alloc `1T` IVF Scan & Stack Bitset (`src/ivf.rs`):** Eliminates per-query `seen` and `idxs` heap allocations on single-threaded queries.
- **Sequential CSR `o-means` Prefix Scoring (`src/ivf.rs`):** Uses contiguous `cell_members_mrl` for L1/L2-friendly Stage-B centroid scoring.
- **Peak Build RAM Cut (`src/builder.rs`):** Frees build-time slabs before reopening (`-0.27 GiB` peak build RAM on LAION-10M).
- **LBA-Sorted Passage Fetch (`src/db.rs`):** Batches cold-SSD passage reads via `PassageStore::fetch_many`.

### Fixed
- **Crash Safety & ID Alignment:** Persists monotonic `next_id` in `ivf.json`, prevents tombstoned max-ID reuse on reopen, makes `save_ivf_index` and `delta.wal` rewrites atomic (`*.tmp` + `sync_all` + `rename`), persists `save_main()` before clearing `delta.wal`, and uses explicit seek in `Stage2Store::append_rows`.
- **Cross-Tier Score Alignment:** Slices delta dot products to `stage2.meta().dims` when merging with truncated Stage-2 hits.
- **Non-768 & `> 768-d` Support:** Fixes centroid row stride on prefix queries, syncs `embed_dims` on `LiveIvfIndex::open`, and folds all tail blocks (`192..D`) for `1024-d`+ models.
- **Linux `io_uring` Safety:** Retries `reap_all_cqes` on `EAGAIN`/`EBUSY` and tears down poisoned thread-local rings on unrecoverable errors.

## [0.3.5] - 2026-12-08
- Zero-OOM streaming `IndexBuilder::build_from_files` (`f32`/`f16`, `tsv`/`jsonl`/`txt`).
- `PaxBlock64` v2 FastScan, mandatory `Q_init` SVD rotation, auto-rank `Int8` Stage-2 (`ParallelPread` + Linux `io_uring` lookahead), and `FSST` passage compression.
