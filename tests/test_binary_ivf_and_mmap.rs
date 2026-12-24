//! Tests for Issue #55: binary `ivf.bin` sidecar (`IVF1`) + `MAP_PRIVATE` mmap `blocks.bin`.

use std::fs;

use mrl_index::builder::IndexBuilder;
use mrl_index::config::SlabResidency;
use mrl_index::db::{MrlDatabase, SearchOpts};
use mrl_index::ivf::{load_ivf_index, load_ivf_index_mmap, load_ivf_meta};

fn make_unit_vecs(n: usize, dims: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n * dims];
    for r in 0..n {
        let mut norm2 = 0.0_f32;
        for c in 0..dims {
            let v = ((r * 131 + c * 17 + r * c * 7) % 997) as f32 / 997.0 - 0.5;
            out[r * dims + c] = v;
            norm2 += v * v;
        }
        let inv = 1.0 / norm2.sqrt();
        for c in 0..dims {
            out[r * dims + c] *= inv;
        }
    }
    out
}

#[test]
fn binary_ivf_roundtrip_and_mmap_cow_tombstone_safety() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let n = 128;
    let vecs = make_unit_vecs(n, dims);
    let _built =
        IndexBuilder::build_from_slice(dir.path(), &vecs, n, dims, None, Some(16)).unwrap();

    // Builder persists binary `ivf.bin` (no bloated `ivf.json`).
    assert!(dir.path().join("ivf.bin").is_file());
    assert!(!dir.path().join("ivf.json").exists());

    // Open via mmap-backed `MrlDatabase::open`.
    let blocks_bytes_before = fs::read(dir.path().join("blocks.bin")).unwrap();
    let mut db = MrlDatabase::open(dir.path()).unwrap();
    assert!(
        db.live().blocks.is_mmap(),
        "blocks.bin should be mmap-backed"
    );

    let q = &vecs[0..dims];
    let opts = SearchOpts {
        k: 5,
        nprobe: 16,
        shortlist: 256,
        ..SearchOpts::default()
    };
    let res = db.search(q, opts.clone()).unwrap();
    assert_eq!(res.hits[0].id, 0);

    // Tombstone ID 0 in memory via MAP_PRIVATE COW: blocks.bin on disk must NOT be mutated!
    assert!(db.delete(0).unwrap());
    let blocks_bytes_after_delete = fs::read(dir.path().join("blocks.bin")).unwrap();
    assert_eq!(
        blocks_bytes_before, blocks_bytes_after_delete,
        "MAP_PRIVATE COW tombstone must never mutate blocks.bin on disk"
    );
    let res2 = db.search(q, opts.clone()).unwrap();
    assert!(res2.hits.iter().all(|h| h.id != 0));

    // Compact + reopen persists tombstone cleanly.
    db.compact().unwrap();
    drop(db);
    let db2 = MrlDatabase::open(dir.path()).unwrap();
    assert!(db2.live().blocks.is_mmap());
    assert_eq!(db2.len(), n - 1);
    let res3 = db2.search(q, opts).unwrap();
    assert!(res3.hits.iter().all(|h| h.id != 0));
}

#[test]
fn legacy_ivf_json_fallback_matches_ivf_bin_bit_identically() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let n = 96;
    let vecs = make_unit_vecs(n, dims);
    let _built =
        IndexBuilder::build_from_slice(dir.path(), &vecs, n, dims, None, Some(16)).unwrap();

    let q = &vecs[7 * dims..8 * dims];
    let opts = SearchOpts {
        k: 10,
        nprobe: 16,
        shortlist: 256,
        ..SearchOpts::default()
    };
    let db_bin = MrlDatabase::open(dir.path()).unwrap();
    let hits_bin: Vec<(u64, f32)> = db_bin
        .search(q, opts.clone())
        .unwrap()
        .hits
        .into_iter()
        .map(|h| (h.id, h.score))
        .collect();
    let ivf_json = serde_json::to_vec_pretty(&db_bin.live().ivf).unwrap();
    drop(db_bin);

    // Replace `ivf.bin` with legacy `ivf.json` (simulating a v0.4.0 index).
    fs::remove_file(dir.path().join("ivf.bin")).unwrap();
    fs::write(dir.path().join("ivf.json"), ivf_json).unwrap();

    let db_json = MrlDatabase::open(dir.path()).unwrap();
    let hits_json: Vec<(u64, f32)> = db_json
        .search(q, opts)
        .unwrap()
        .hits
        .into_iter()
        .map(|h| (h.id, h.score))
        .collect();
    assert_eq!(hits_bin, hits_json);
}

#[test]
fn rejects_truncated_corrupt_and_oversized_ivf_bin_before_alloc() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let vecs = make_unit_vecs(64, dims);
    let _built =
        IndexBuilder::build_from_slice(dir.path(), &vecs, 64, dims, None, Some(16)).unwrap();

    let bin_path = dir.path().join("ivf.bin");
    let orig = fs::read(&bin_path).unwrap();

    // 1. Corrupt payload byte -> CRC32 mismatch
    let mut bad_crc = orig.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xFF;
    fs::write(&bin_path, &bad_crc).unwrap();
    assert!(load_ivf_meta(dir.path()).is_err());

    // 2. Truncated file -> size mismatch before allocation
    fs::write(&bin_path, &orig[..orig.len() - 4]).unwrap();
    assert!(load_ivf_meta(dir.path()).is_err());

    // 3. Crafted oversized header (nlist = 500_000, dims = 768 on 64-byte file) -> rejected before alloc
    let mut crafted = [0u8; 64];
    crafted[0..4].copy_from_slice(b"IVF1");
    crafted[4..8].copy_from_slice(&1u32.to_le_bytes());
    crafted[8..12].copy_from_slice(&500_000u32.to_le_bytes());
    crafted[12..16].copy_from_slice(&768u32.to_le_bytes());
    fs::write(&bin_path, crafted).unwrap();
    assert!(load_ivf_meta(dir.path()).is_err());

    // Restore valid ivf.bin and verify both load_ivf_index and load_ivf_index_mmap succeed.
    fs::write(&bin_path, &orig).unwrap();
    let (v_blocks, v_ivf) = load_ivf_index(dir.path()).unwrap();
    let (m_blocks, m_ivf) = load_ivf_index_mmap(dir.path(), SlabResidency::DirectNvme).unwrap();
    assert_eq!(v_blocks.len(), m_blocks.len());
    assert_eq!(v_ivf.row_perm, m_ivf.row_perm);
}
