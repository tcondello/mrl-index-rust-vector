use super::*;
use crate::block::source;
use crate::quantize::encode_block;

#[test]
fn safetensors_bf16_roundtrip_and_fused_ingest_equivalence() {
    let cfg = Gemma2Config::micro_test();
    let model = Gemma2Embedder::new_deterministic(cfg.clone(), 42);

    // Verify BF16 SafeTensors serialization + zero-copy parsing roundtrip
    let st_bytes = model.to_safetensors_bf16();
    let loaded =
        Gemma2Embedder::from_safetensors_bytes(cfg, &st_bytes).expect("load from BF16 safetensors");
    assert!(loaded.pinned_prefix_cache().is_some());

    // Build a ragged batch of 4 variable-length passages
    let texts = [
        "apple silicon unified memory zero copy metal shaders",
        "matryoshka representation learning bitplane rabitq fast walsh hadamard",
        "short query",
        "gemma two transformer rotary position embeddings grouped query attention softcapping",
    ];
    let mut tokens = Vec::new();
    let mut cu_seqlens = vec![0u32];
    for t in &texts {
        let seq = loaded.tokenize_u32(t);
        tokens.extend_from_slice(&seq);
        cu_seqlens.push(tokens.len() as u32);
    }
    let batch = PackedTokenBatch {
        tokens: &tokens,
        cu_seqlens: &cu_seqlens,
    };

    // 1. Diagnostic full vectors -> standard encode_block (runtime FWHT)
    let vecs = loaded.embed_packed(batch);
    let refs: Vec<&[f32]> = vecs.iter().map(|v| v.as_slice()).collect();
    let ts = [100u32, 101, 102, 103];
    let srcs = [source::DOC; 4];
    let block_unfused = encode_block(&refs, &ts, &srcs, EMBED_DIMS_768);

    // 2. Fused ingest_packed_to_paxblocks (offline-folded W_full, zero runtime FWHT!)
    let mut out_blocks = [PaxBlock64::zeroed(); 1];
    loaded.ingest_packed_to_paxblocks(batch, &ts, &srcs, &mut out_blocks);
    let block_fused = &out_blocks[0];

    assert!(block_fused.verify_crc());
    assert_eq!(block_unfused.as_bytes(), block_fused.as_bytes());
}

#[test]
fn query_session_and_cascaded_shortlist_rerank() {
    let cfg = Gemma2Config::micro_test();
    let model = Gemma2Embedder::new_deterministic(cfg, 1337);

    let passages = [
        "rust vector search bitplane quantization",
        "chocolate chip cookies baking recipe",
        "apple metal shading language simdgroup ballot",
        "rust bitplane vector index retrieval engine",
        "gardening tips for spring tomatoes",
        "transformer prefill kv cache ragged flash attention",
    ];

    let mut tokens = Vec::new();
    let mut cu_seqlens = vec![0u32];
    for p in &passages {
        let seq = model.tokenize_u32(p);
        tokens.extend_from_slice(&seq);
        cu_seqlens.push(tokens.len() as u32);
    }
    let batch = PackedTokenBatch {
        tokens: &tokens,
        cu_seqlens: &cu_seqlens,
    };

    let session = model.begin_query("rust vector bitplane index");
    let priors = vec![0.5f32; passages.len()];
    let top2 = model.score_shortlist_packed(&session, batch, &priors, 2);
    assert_eq!(top2.len(), 2);
    assert!(top2[0].1 >= top2[1].1);
}

#[test]
fn real_hf_embeddinggemma2_snapshot_matches_pytorch_reference() {
    // Opt-in: set GEMMA2_SNAPSHOT to a local google/embeddinggemma-2 dir.
    let snap = match std::env::var_os("GEMMA2_SNAPSHOT") {
        Some(p) => std::path::PathBuf::from(p),
        None => return,
    };
    if !snap.exists() {
        return;
    }
    let model =
        Gemma2Embedder::from_hf_snapshot_dir(snap).expect("load real google/embeddinggemma-2");
    let toks = model.tokenize_u32("title: none | text: hello world");
    assert_eq!(
        toks,
        vec![2, 3250, 236787, 7293, 1109, 1816, 236787, 29104, 1902, 1]
    );

    let vecs = model.embed(&["title: none | text: hello world".to_string()]);
    let v = &vecs[0];
    let expected_first8 = [
        -0.030133624f32,
        0.015779221,
        0.058494147,
        -0.006499115,
        -0.034399293,
        0.052333385,
        0.009479246,
        0.023_146_16,
    ];
    for (i, (&got, &exp)) in v[..8].iter().zip(expected_first8.iter()).enumerate() {
        let diff = (got - exp).abs();
        assert!(
            diff < 1e-4,
            "coord {i} mismatch vs PyTorch reference: got {got}, expected {exp} (diff {diff})"
        );
    }
}
