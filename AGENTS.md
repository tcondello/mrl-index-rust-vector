# AGENTS.md — Repository Contract for `mrl-index-rust-vector`

This document defines the architectural invariants, locked defaults, and workflow rules for contributors and coding agents working on this repository.

## 1. Repository Layout

- **`src/`** — Pure, dataset-agnostic core Rust vector index engine (`mrl-index`).
  - Zero dataset-specific loaders, benchmark harnesses, or evaluation scripts.
  - `default = []` in `Cargo.toml`; CLI dependencies (`clap`, `anyhow`, etc.) are strictly gated behind `--features cli`.
- **`benchmarks/`** — Standalone benchmark crate (`benchmarks/Cargo.toml`), dataset loaders, evaluation harnesses, and `benchmarks/scripts/` (plus `benchmarks/SKILL.md`).
- **`benches/`** — Standard Cargo microbenchmarks (`[[bench]]` targets) only.
- **`python/`** — Self-contained `PyO3` + `rust-numpy` + `maturin` Python bindings (`mrl_index`) depending on the root crate via `path = ".."`. Root `cargo test --release` must always build cleanly without Python headers.

## 2. Locked Engine Defaults & Invariants (`EngineConfig::default()`)

Do not weaken or silently alter the locked zero-config stack or on-disk formats (`PaxBlock64` v2, `Stage2`, `rotation.f32`, `eden_prefix.json`, `FSST`):

- **`embed_dims = 768`** (Matryoshka / dense float embeddings; `dims >= 192`).
- **Mandatory `OrthogonalRotation` SVD (`Q_init`):** Fitted from sample (`OrthogonalRotation::fit_svd_from_sample`) and persisted in `rotation.f32`.
- **Auto-Rank `Int8` Stage-2 (`ParallelPread`):** Automatic effective-rank detection (`stage2_dims`), `Stage2Bits::Bit8`, and `ParallelPread` default query IO mode.
- **`PaxBlock64` v2 (`64 B/vec`):** Pre-packed nibble layout for full-block SIMD FastScan.
- **`FSST` Passages:** Byte-exact UTF-8 passage compression when texts are provided.
- **`shortlist_cand >= 256`:** Minimum rerank shortlist floor.
- **Ablation Gating:** Any paper-ablation switches (`MidCodec::EdenB1`, `StrataDepth::L0Only`, unrotated bypass, etc.) must remain strictly behind `--features ablation`.

## 3. Repository Hygiene & Git Workflow

- **Never commit large data or artifacts:** Do not commit `bench_data/`, `bench_indexes/`, `bench_results/`, or binary embedding/model files (`.pt`, `.f32`, `.f16bin`, `.i32bin`, `.f32bin`).
- **Branching:** Always pull and branch off latest `main` (`git checkout -b <type>/<topic> main`).
- **Required Verification Gates (before pushing / opening a PR):**
  1. `cargo fmt --all -- --check` (zero diffs)
  2. `cargo clippy --all-targets -- -D warnings` (zero warnings)
  3. `cargo test --release` (100% passing)
  - When touching ablation-gated code, also run `cargo clippy --all-targets --all-features -- -D warnings` and `cargo test --release --all-features`.
  - When touching `python/`, also run `maturin develop --release --manifest-path python/Cargo.toml` and `pytest python/tests/`.
- **PR Policy:** Open pull requests against `main` and wait for CI checks and explicit approval before merging. Never auto-merge PRs without approval.

## 4. Audit, Release & Communication Conventions

- **Terminology:** Report memory footprints as **Query RAM** and **Build RAM** (not "RSS") in user-facing tables, docs, and PR descriptions.
- **Standard Reference Embedding Model:** Use `jinaai/jina-embeddings-v5.1-omni-nano` (`768-d` Matryoshka, multimodal text/image/audio/video) as the standard embedding model for new benchmarks, prototypes, and examples until further notice (while keeping `src/` strictly model-agnostic).
- **Untrusted Index Boundary:** Treat index directories passed to `open()` as untrusted input—use checked header arithmetic, enforce path confinement inside the index directory, validate cross-file shapes (`blocks.bin`, `ivf`, `rotation.f32`, `stage2.bin`, `passages/`), bound allocations, and never silently truncate a corrupt WAL.
- **Issue-Driven Handoffs:** When a review or scoped PR uncovers out-of-scope structural, performance, or security bottlenecks, log them as scoped GitHub Issues (with `AGENTS.md` gates) instead of silently dropping them.
- **Release Packaging Check:** Before cutting a release tag, run `cargo publish --dry-run --allow-dirty` and verify the packaged crate stays lean (`< 1 MiB`, excluding `scripts/` and `bench_*/`).
