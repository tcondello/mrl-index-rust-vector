//! Integration tests for Issue #59: fetch_text on tombstoned IDs & strict Stage-2 ordinal check.

use mrl_index::builder::IndexBuilder;
use mrl_index::db::MrlDatabase;

fn make_unit_vecs(n: usize, dims: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n * dims];
    for r in 0..n {
        let mut norm2 = 0.0_f32;
        for c in 0..dims {
            let v = ((r * 29 + c * 13) % 97) as f32 / 97.0 - 0.5;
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
fn fetch_text_returns_none_for_tombstoned_main_and_delta_ids() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let vecs = make_unit_vecs(64, dims);
    let texts: Vec<String> = (0..64).map(|i| format!("passage {i}")).collect();
    let built = IndexBuilder::build_from_slice(dir.path(), &vecs, 64, dims, Some(&texts), Some(16))
        .unwrap();
    let mut db = MrlDatabase::from_built(built);

    assert_eq!(db.fetch_text(5).unwrap().as_deref(), Some("passage 5"));
    assert!(db.delete(5).unwrap());
    assert_eq!(
        db.fetch_text(5).unwrap(),
        None,
        "tombstoned main-slab ID must return Ok(None) from fetch_text"
    );

    let extra = make_unit_vecs(1, dims);
    let delta_id = db.add(&extra, Some("live delta doc"), 10, 1).unwrap();
    assert_eq!(
        db.fetch_text(delta_id).unwrap().as_deref(),
        Some("live delta doc")
    );
    assert!(db.delete(delta_id).unwrap());
    assert_eq!(
        db.fetch_text(delta_id).unwrap(),
        None,
        "tombstoned delta ID must return Ok(None) from fetch_text"
    );
}

#[test]
fn compact_delta_rejects_out_of_order_id_below_stage2_n() {
    let dir = tempfile::tempdir().unwrap();
    let dims = 192;
    let vecs = make_unit_vecs(64, dims);
    let built =
        IndexBuilder::build_from_slice(dir.path(), &vecs, 64, dims, None, Some(16)).unwrap();
    let mut db = MrlDatabase::from_built(built);

    // Tombstone ID 5 in main slab (so it's absent from row_perm), then inject ID 5 into delta
    // directly (below stage2.meta().n == 64) to trigger the strict Stage-2 ordinal check.
    assert!(db.delete(5).unwrap());
    let q = make_unit_vecs(1, dims);
    let rot_q = db.live().rotation.rotate_doc_centered(&q);
    db.live_mut().delta.append(5, &rot_q, 0, 1).unwrap();

    let err = db
        .compact()
        .expect_err("compact_delta must reject uncompacted delta id < stage2.meta().n");
    assert!(
        err.to_string().contains("stage2.meta().n"),
        "unexpected error: {err}"
    );
}
