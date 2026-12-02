#!/usr/bin/env bash
set -euo pipefail

# Resumable Hugging Face Hub downloader for astr010/fineweb-edu-100m-embeddinggemma2.
# Usage:
#   benchmarks/scripts/pull_fineweb_37m.sh [--num-shards 37] [--out-dir bench_data/fineweb_37m] [--no-gt]

REPO_ID="astr010/fineweb-edu-100m-embeddinggemma2"
NUM_SHARDS=37
OUT_DIR="bench_data/fineweb_37m"
INCLUDE_GT=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num-shards)
      NUM_SHARDS="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --no-gt)
      INCLUDE_GT=0
      shift 1
      ;;
    -h|--help)
      echo "Usage: $0 [--num-shards N] [--out-dir DIR] [--no-gt]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p "${OUT_DIR}"
export HF_XET_HIGH_PERFORMANCE=1

FILES=("queries.f32bin")
for ((i = 0; i < NUM_SHARDS; i++)); do
  FILES+=("$(printf 'shards/shard_%03d.f16bin' "$i")")
done

echo "[pull_fineweb_37m] Repo: ${REPO_ID} -> ${OUT_DIR} (${NUM_SHARDS} shards + queries.f32bin)"
hf download "${REPO_ID}" \
  --repo-type dataset \
  --local-dir "${OUT_DIR}" \
  "${FILES[@]}"

if [[ "${INCLUDE_GT}" -eq 1 ]]; then
  echo "[pull_fineweb_37m] Downloading ground-truth files (best-effort for gt_top100.ibin / gt_ids.i32bin / gt_meta.json)..."
  for gt_file in gt_top100.ibin gt_ids.i32bin gt_meta.json; do
    hf download "${REPO_ID}" \
      --repo-type dataset \
      --local-dir "${OUT_DIR}" \
      "${gt_file}" 2>/dev/null || true
  done
fi

echo "[pull_fineweb_37m] Done. Disk usage:"
du -sh "${OUT_DIR}"
