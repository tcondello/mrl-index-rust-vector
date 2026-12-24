# Contributing to `mrl-index`

Thank you for your interest in contributing! `mrl-index` is a local-first, disk-backed Rust vector + text retrieval engine focused on predictable `< 1 GiB` Query RAM and zero-OOM streaming builds.

## Repository Layout

- `src/` — Pure, dataset-agnostic Rust vector engine (`default = []`; CLI behind `--features cli`, EmbeddingGemma-2 behind `--features embed-gemma`, paper ablations behind `--features ablation`).
- `python/` — Self-contained PyO3 + `rust-numpy` + `maturin` Python bindings (`mrl_index`).
- `examples/` — Runnable Rust examples (`cargo run --example quickstart`).
- `benchmarks/` — Standalone benchmark crate (`benchmarks/Cargo.toml`) and dataset evaluation harnesses.
- `benches/` — Criterion microbenchmarks (`cargo bench`).

## Development Setup

```bash
# Rust checks & release tests (default core + all features)
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo clippy --all-targets --all-features -- -D warnings
cargo test --release --all-features

# Python bindings (optional)
python3 -m venv .venv
.venv/bin/pip install maturin numpy pytest
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release --manifest-path python/Cargo.toml
.venv/bin/pytest -v python/tests/
```

## Pull Request Guidelines

1. Branch off latest `main` (`git checkout -b <type>/<topic> main`).
2. Keep `src/` dataset-agnostic and preserve on-disk format compatibility (`PaxBlock64` v2, `rotation.f32`, `stage2.bin`, `FSST`, `delta.wal`).
3. Never commit datasets, indexes, or large binary artifacts (`bench_data/`, `bench_indexes/`, `bench_results/`, `.f16bin`, `.f32bin`, `.pt`).
4. Ensure all CI checks (`Rust Linux` and `Python bindings`) pass before requesting review.
