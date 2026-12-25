# `mrl-index` On-Disk Format & Crash-Recovery Specification

An `mrl-index` database is a **self-contained directory** with no external daemon or metadata server. Moving or copying the directory (or downloading it from Hugging Face Hub / S3) preserves the complete index, live WAL, and compressed UTF-8 payload store.

---

## 1. Directory Layout (`MrlDatabase` / `LiveIvfIndex`)

| File / Directory | Format | Purpose | Loaded in RAM at Query Time? |
| :--- | :--- | :--- | :--- |
| `config.json` | UTF-8 JSON | Persisted `EngineConfig` (`embed_dims`, `ivf_nlist`, `stage2_*`, `passage_compression`, `wal_sync_all`). | Parsed once on `open()` |
| `rotation.f32` + `rotation.json` | Little-endian binary + JSON | Mandatory orthogonal SVD matrix $Q \in O(d)$ (`rotation.f32` v1/v2) + singular-value metadata & `recommended_stage2_dims`. | Yes (`d × d × 4 B`, ~2.25 MiB @ 768-d) |
| `eden_prefix.json` | UTF-8 JSON | EDEN-prod 4-bit prefix quantizer parameters (prefix mean, seed, bit-depth). | Yes (< 2 KiB) |
| `blocks.bin` | Contiguous `4,096 B` `PaxBlock64` v2 slabs | Stage-1 bitplane-transposed quantized vectors (`64` vectors per `4 KiB` block = `64 B/vec`). | Yes (`MAP_PRIVATE` `mmap`, `64 B/vec`) |
| `ivf.bin` *(or legacy `ivf.json`)* | Binary `IVF1` + CRC32 (JSON fallback) | IVF centroids (`centroids`, `centroids_mrl`), optional `omeans` coarse cells, `cluster_ranges`, `row_perm` (`packed_slot → corpus_id`), and monotonic `next_id`. | Yes |
| `stage2.bin` | Binary header (`64 B` v1/v2 or `4,096 B` v3) + fixed-stride rows | Auto-rank `Int8` Stage-2 quantized vectors (`f16 min + f16 scale + stage2_dims × u8` = `516 B/vec` @ 512-d in v2, or `512 B/vec` page-aligned @ 508-d in v3). | **No** (`ParallelPread` / `IoUring` default = `0 GiB` extra RAM) |
| `metadata.bin` *(optional)* | Binary Roaring-bitmap index + CRC32 | Physical-slot-aligned Roaring bitmaps for categorical fields + opt-in sorted numeric range columns (`FilterExpr`). | Only when present |
| `delta/delta.wal` | CRC32-framed append-only WAL | Uncompacted live inserts (full-dim rotated `f32`, `timestamp`, `source_mask`) and durable tombstones. | Replayed into in-memory `DeltaBuffer` on `open()` |
| `passages/` | `passages.bin`, `passages.idx`, `fsst.table`, `manifest.json` | Optional `FSST`-compressed UTF-8 passages/payloads with `O(1)` offset table. | `passages.idx` + `2 KiB` FSST table only (`passages.bin` read via `pread`) |

---

## 2. Binary File Headers

### `blocks.bin` (`PaxBlock64` v2 — `4,096 B` aligned)
- Sequence of `4,096`-byte `#[repr(C, align(64))]` `PaxBlock64` structs (`64` vectors per block), loaded via `MAP_PRIVATE` `mmap`.
- Each 64-byte `BlockHeader` stores `min_timestamp: u32`, `max_timestamp: u32`, `source_mask: u32` (`SLACK`/`EMAIL`/`CODE`/`DOC`/`IMAGE`/`AUDIO`/`VIDEO`), `coarse_cluster_id: u16`, `block_flags: u16` (carries the v2 layout flag), `tombstone_mask: u64`, `crc32c: u32`, and `36 B` reserved padding.
- Payload stores pre-packed 4-bit EDEN-prod prefix nibbles (`0..64`), 1-bit RaBitQ mid-band (`64..192`), and folded 1-bit tail (`192..D`) for AVX2/NEON FastScan.

### `ivf.bin` (Default `IVF1` Binary Sidecar; `ivf.json` Legacy Fallback)
- Header: `magic = "IVF1"`, format version, CRC32 checksum, and validated section lengths before allocation.
- Payload: raw little-endian `f32` `centroids` / `centroids_mrl`, optional `omeans` coarse cells + CSR member table, `cluster_ranges`, `row_perm: [u32]`, and monotonic `next_id: u64`.
- `load_ivf_index` prefers `ivf.bin` and falls back to `ivf.json` when opening older indexes, applying identical cross-file shape validation (`centroids`, `omeans`, `cluster_ranges`, `row_perm` vs. `blocks.bin`) to both.

### `rotation.f32` (v1 & v2)
- Header (`16 B`): `magic = "ROT1"` (`u32`), `version` (`1` or `2`), `rows: u32`, `cols: u32`.
- Payload: row-major `rows × cols` `f32` matrix $Q$.
- Version `2` appends `mean_rot: [f32; rows]` (`Q · μ`) after the matrix (retained for compatibility; production IVF routing uses uncentered $Q x$).

### `stage2.bin` (v1, v2 & v3)
- Header (`64 B` for v1/v2, `4,096 B` zero-padded for v3; little-endian):
  - `0..4`: `magic = "S2QR"`
  - `4..8`: `version` (`1` legacy, `2` default, `3` opt-in 4 KiB page-aligned)
  - `8..16`: `n: u64` (corpus-id ordinal count)
  - `16..20`: `dims: u32` (stored Stage-2 dims)
  - `20..24`: `bits: u32` (`2`, `4`, or `8`)
  - `24..28`: `bytes_per_vec: u32` (exact encoded length for v1/v2; power-of-two 4 KiB divisor stride for v3)
  - `28..32`: `quant_mode: u32` (`Full4Bit` / `Residual4Bit` / `Residual2Bit`)
  - `32..36`: `stage2_dims: u32`
  - `36..40`: `data_offset: u32` (`4096` for v3; omitted / `64` for v1/v2)
- Rows begin at `data_offset` (`64` in v1/v2, `4096` in v3), indexed directly by corpus ID `id` at `data_offset + id * bytes_per_vec`. In v3, `STAGE2_V3_BIT8_512B_DIMS = 508` packs `4 B (f16 min + f16 scale) + 508 × u8` = exact `512 B/vec` (`8` rows per 4 KiB page, `0.00%` split-page reads). Tombstoned gaps during sparse compaction are zero-padded so corpus IDs remain 1:1 ordinal-aligned.

### `delta/delta.wal`
- Header (`16 B`): `magic = "DLT1"`, `version = 1`, `dims: u32`, `reserved = 0`.
- Frames: `rec_len: u32 | crc32: u32 | kind: u8 | payload...`
  - `kind = 1` (`Append`): `id: u64 | timestamp: u32 | source: u32 | emb: [f32; dims]`
  - `kind = 2` (`Tombstone`): `id: u64`
- Partial or CRC-mismatched trailing frames are safely ignored on replay.

---

## 3. Crash-Recovery & Atomicity Guarantees

1. **Atomic Slab & Metadata Persistence:** `save_ivf_index` writes `blocks.bin.tmp` and `ivf.json.tmp`, calls `sync_all()`, and atomically renames them over `blocks.bin` and `ivf.json`.
2. **Compaction Ordering:** `build_ivf` and `compact_delta` always append/persist `stage2.bin` and call `save_main()` **before** truncating `delta/delta.wal`. If a crash occurs between `save_main()` and `clear_atomic()`, `LiveIvfIndex::open` deduplicates any replayed delta IDs already present in `ivf.row_perm`.
3. **Atomic WAL Rewrite:** `DeltaBuffer::open_or_create` and `clear_atomic` write `delta.wal.tmp`, call `sync_all()`, and atomically rename onto `delta.wal` (never truncating `delta.wal` in place).
4. **Seek-Based Stage-2 Appends:** `Stage2Store::append_rows` seeks explicitly to `64 + meta.n * bytes_per_vec`, writes rows + `set_len` + `sync_all()`, and updates header `n` last—making appends immune to orphaned tail bytes from an interrupted prior append.
5. **Monotonic ID High-Water Mark:** `next_id` is persisted in `ivf.json` and recomputed on `open()` as the max across `ivf.next_id`, live `row_perm + 1`, `delta`, `external_tombstones + 1`, and `stage2.meta().n`, preventing ID reuse across tombstones.
6. **Per-Frame WAL Durability:** Buffered `flush()` by default for sub-millisecond live inserts; set `EngineConfig::wal_sync_all = true` for strict `sync_all()` on every append and tombstone.
