//! Adversarial malformed-index hardening tests for Issue #60.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};

use mrl_index::block::PaxBlock64;
use mrl_index::builder::IndexBuilder;
use mrl_index::config::EngineConfig;
use mrl_index::db::MrlDatabase;
use mrl_index::ivf::{load_ivf_index, load_ivf_index_verified, IvfIndex};
use mrl_index::passage::{PassageIndexEntry, PassageRecord, PassageStore};
use mrl_index::rotation::{
    OrthogonalRotation, ROTATION_HEADER_BYTES, ROTATION_MAGIC, ROTATION_VERSION,
};
use mrl_index::stage2::{Stage2Bits, Stage2QuantMode, Stage2Store};

fn make_unit_vecs(n: usize, dims: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n * dims];
    for r in 0..n {
        let mut norm2 = 0.0_f32;
        for c in 0..dims {
            let v = ((r * 31 + c * 17) % 101) as f32 / 101.0 - 0.5;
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
fn rejects_dict_file_path_traversal() {
    for bad_name in [
        "../secret.dict",
        "/etc/passwd",
        "subdir/fsst.table",
        "..\\secret.dict",
        "",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut ps = PassageStore::open(dir.path()).unwrap();
        ps.append(PassageRecord {
            id: 0,
            text: "hello world".into(),
            timestamp: 0,
            source: 0,
            meta: serde_json::json!({}),
            tokens: Vec::new(),
        })
        .unwrap();
        ps.flush().unwrap();
        drop(ps);

        let manifest = serde_json::json!({
            "passages_fsst": true,
            "codec": "fsst",
            "dict_file": bad_name,
        });
        fs::write(dir.path().join("manifest.json"), manifest.to_string()).unwrap();

        let err = PassageStore::open_readonly(dir.path())
            .err()
            .expect("traversal dict_file must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("untrusted manifest dict_file"),
            "unexpected error for {bad_name:?}: {msg}"
        );
    }
}

#[test]
fn rejects_crafted_4gib_passage_lengths_without_oom() {
    let dir = tempfile::tempdir().unwrap();
    let mut ps = PassageStore::open(dir.path()).unwrap();
    ps.append(PassageRecord {
        id: 0,
        text: "short passage".into(),
        timestamp: 0,
        source: 0,
        meta: serde_json::json!({}),
        tokens: Vec::new(),
    })
    .unwrap();
    ps.flush().unwrap();
    drop(ps);

    // Overwrite entry 0 in passages.idx with text_len = u32::MAX (~4 GiB).
    let crafted = PassageIndexEntry {
        file_offset: 32,
        text_len: u32::MAX,
        token_len: 0,
        token_offset: 0,
    };
    fs::write(
        dir.path().join("passages.idx"),
        bytemuck::bytes_of(&crafted),
    )
    .unwrap();

    let ps = PassageStore::open_readonly(dir.path()).unwrap();
    assert!(
        ps.fetch_text(0).is_err(),
        "4 GiB text_len must fail cleanly without allocating"
    );

    // Also test FSST with crafted 4 GiB comp_len in passages.bin.
    let fdir = tempfile::tempdir().unwrap();
    let texts: Vec<String> = (0..16).map(|i| format!("sample passage {i}")).collect();
    let (_fps, _) = PassageStore::build_fsst_texts(fdir.path(), &texts, 16).unwrap();
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(fdir.path().join("passages.bin"))
            .unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&u32::MAX.to_le_bytes()).unwrap();
    }
    let fps = PassageStore::open_readonly(fdir.path()).unwrap();
    assert!(
        fps.fetch_text(0).is_err(),
        "4 GiB FSST comp_len must fail cleanly without OOM"
    );
}

#[test]
fn rejects_malformed_ivf_json_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let vecs = make_unit_vecs(64, dims);
    let _built =
        IndexBuilder::build_from_slice(dir.path(), &vecs, 64, dims, None, Some(16)).unwrap();

    // 1. cluster_dims < 64
    // Current builds persist `ivf.bin`. Materialize the legacy `ivf.json` fallback
    // so the same malformed-metadata cases still exercise untrusted loading.
    let ivf_path = dir.path().join("ivf.json");
    if !ivf_path.exists() {
        let (_blocks, ivf) = load_ivf_index(dir.path()).unwrap();
        let bin_path = dir.path().join("ivf.bin");
        if bin_path.exists() {
            fs::remove_file(&bin_path).unwrap();
        }
        fs::write(&ivf_path, serde_json::to_string(&ivf).unwrap()).unwrap();
    }
    let orig = fs::read_to_string(&ivf_path).unwrap();
    let mut ivf: IvfIndex = serde_json::from_str(&orig).unwrap();
    ivf.cluster_dims = 32;
    fs::write(&ivf_path, serde_json::to_string(&ivf).unwrap()).unwrap();
    assert!(load_ivf_index(dir.path()).is_err());

    // 2. Truncated centroids
    let mut ivf: IvfIndex = serde_json::from_str(&orig).unwrap();
    ivf.centroids.truncate(10);
    fs::write(&ivf_path, serde_json::to_string(&ivf).unwrap()).unwrap();
    assert!(load_ivf_index(dir.path()).is_err());

    // 3. Out-of-bounds cluster_ranges
    let mut ivf: IvfIndex = serde_json::from_str(&orig).unwrap();
    ivf.cluster_ranges[0] = (0, 999_999);
    fs::write(&ivf_path, serde_json::to_string(&ivf).unwrap()).unwrap();
    assert!(load_ivf_index(dir.path()).is_err());

    // 4. Mismatched row_perm length
    let mut ivf: IvfIndex = serde_json::from_str(&orig).unwrap();
    ivf.row_perm.pop();
    fs::write(&ivf_path, serde_json::to_string(&ivf).unwrap()).unwrap();
    assert!(load_ivf_index(dir.path()).is_err());

    // Restore valid ivf.json and confirm load succeeds.
    fs::write(&ivf_path, &orig).unwrap();
    assert!(load_ivf_index(dir.path()).is_ok());
}

#[test]
fn rejects_mismatched_rotation_and_oversized_stage2_and_bad_config() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let vecs = make_unit_vecs(64, dims);
    let _built =
        IndexBuilder::build_from_slice(dir.path(), &vecs, 64, dims, None, Some(16)).unwrap();

    // 1. Invalid config.json (shortlist_cand = 0) rejected by MrlDatabase::open
    let cfg_path = dir.path().join("config.json");
    let orig_cfg = fs::read_to_string(&cfg_path).unwrap();
    let mut bad_cfg: EngineConfig = serde_json::from_str(&orig_cfg).unwrap();
    bad_cfg.shortlist_cand = 0;
    fs::write(&cfg_path, serde_json::to_string(&bad_cfg).unwrap()).unwrap();
    assert!(MrlDatabase::open(dir.path()).is_err());
    fs::write(&cfg_path, &orig_cfg).unwrap();

    // 2. Crafted oversized rotation.f32 header (rows = 100_000, cols = 100_000) rejected before alloc
    let bad_rot_path = dir.path().join("bad_rotation.f32");
    let mut hdr = [0u8; ROTATION_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&ROTATION_MAGIC);
    hdr[4..8].copy_from_slice(&ROTATION_VERSION.to_le_bytes());
    hdr[8..12].copy_from_slice(&100_000u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&100_000u32.to_le_bytes());
    fs::write(&bad_rot_path, hdr).unwrap();
    assert!(OrthogonalRotation::load(&bad_rot_path).is_err());

    // 3. Mismatched rotation cols (192x128 on 192-d index) rejected cleanly on open
    let orig_rot = fs::read(dir.path().join("rotation.f32")).unwrap();
    let rect = OrthogonalRotation::from_row_major(dims, 128, vec![0.0_f32; dims * 128]).unwrap();
    rect.save(dir.path().join("rotation.f32")).unwrap();
    assert!(MrlDatabase::open(dir.path()).is_err());
    fs::write(dir.path().join("rotation.f32"), &orig_rot).unwrap();

    // 4. Oversized stage2.bin dims (256 > index dims 192) rejected cleanly on open
    let orig_s2 = fs::read(dir.path().join("stage2.bin")).unwrap();
    let wider = make_unit_vecs(64, 256);
    Stage2Store::build_from_f32_with_dims(
        dir.path().join("stage2.bin"),
        |i| &wider[i * 256..(i + 1) * 256],
        64,
        256,
        Some(256),
        Stage2QuantMode::Full4Bit,
        Stage2Bits::Bit8,
    )
    .unwrap();
    assert!(MrlDatabase::open(dir.path()).is_err());
    fs::write(dir.path().join("stage2.bin"), &orig_s2).unwrap();
    assert!(MrlDatabase::open(dir.path()).is_ok());
}

#[test]
fn verifies_paxblock64_crc_and_supports_readonly_open() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let vecs = make_unit_vecs(64, dims);
    let texts: Vec<String> = (0..64).map(|i| format!("doc {i}")).collect();
    let _built =
        IndexBuilder::build_from_slice(dir.path(), &vecs, 64, dims, Some(&texts), Some(16))
            .unwrap();

    // Valid index passes full CRC verification and read-only passage open.
    let db = MrlDatabase::open_verified(dir.path(), true).unwrap();
    assert_eq!(db.len(), 64);
    assert!(db.passages().unwrap().is_read_only());
    drop(db);

    // Read-only PassageStore::open_readonly on an incomplete/missing dir must NOT create files.
    let empty_dir = tempfile::tempdir().unwrap();
    assert!(PassageStore::open_readonly(empty_dir.path()).is_err());
    assert!(!empty_dir.path().join("passages.bin").exists());
    assert!(!empty_dir.path().join("passages.idx").exists());

    // Flip a byte inside blocks.bin payload and verify CRC check rejects it.
    let blocks_path = dir.path().join("blocks.bin");
    let mut raw = fs::read(&blocks_path).unwrap();
    let payload_off = std::mem::size_of::<PaxBlock64>() - 16;
    raw[payload_off] ^= 0xFF;
    fs::write(&blocks_path, &raw).unwrap();

    assert!(load_ivf_index_verified(dir.path(), true).is_err());
    assert!(MrlDatabase::open_verified(dir.path(), true).is_err());
}
