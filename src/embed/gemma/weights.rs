//! Model configuration, layer weights, KV-cache, and SafeTensors I/O for `Gemma2Embedder`.

use std::collections::HashMap;

use half::{bf16, f16};

use crate::block::EMBED_DIMS_768;

#[derive(Debug, Clone)]
pub struct Gemma2Config {
    /// Vocabulary size (262,144 for Gemma-2 SentencePiece).
    pub vocab_size: usize,
    /// Transformer hidden dimension `d_model`.
    pub hidden_size: usize,
    /// GeGLU intermediate MLP dimension.
    pub intermediate_size: usize,
    /// Total transformer layers `L`.
    pub num_hidden_layers: usize,
    /// Speculative early-exit layer index (`1..=num_hidden_layers`).
    pub early_exit_layer: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (Grouped-Query Attention).
    pub num_key_value_heads: usize,
    /// Head dimension `d_head`.
    pub head_dim: usize,
    /// Output embedding dimension (fixed at 768 for MRL PaxBlock64).
    pub embed_dims: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`10000.0`).
    pub rope_theta: f32,
    /// Gemma-2 attention logit softcapping (`50.0`).
    pub attn_logit_softcapping: Option<f32>,
    /// Maximum tokens evaluated per candidate in Stage-A shortlist pruning.
    pub stage1_max_tokens: usize,
    /// Fraction of shortlist candidates kept after Stage-A early-layer pruning (`0.25` = top 25%).
    pub stage1_keep_ratio: f32,
}

impl Gemma2Config {
    /// Production `google/embeddinggemma-2` (`EmbeddingGemma2TextModel` @ 768-d MRL) configuration.
    pub fn gemma2_768() -> Self {
        Self {
            vocab_size: 262_144,
            hidden_size: 512,
            intermediate_size: 2048,
            num_hidden_layers: 24,
            early_exit_layer: 8,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            embed_dims: EMBED_DIMS_768,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            attn_logit_softcapping: None,
            stage1_max_tokens: 64,
            stage1_keep_ratio: 0.25,
        }
    }

    /// Compact deterministic configuration for fast local unit/e2e testing and prototyping
    /// without requiring a multi-hundred-MB weight download.
    pub fn micro_test() -> Self {
        Self {
            vocab_size: 262_144,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 3,
            early_exit_layer: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            embed_dims: EMBED_DIMS_768,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            attn_logit_softcapping: Some(50.0),
            stage1_max_tokens: 32,
            stage1_keep_ratio: 0.50,
        }
    }
}

/// Weights for a single Gemma-2 / `EmbeddingGemma2EncoderLayer` Transformer layer.
#[derive(Debug, Clone)]
pub struct Gemma2LayerWeights {
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub rope_theta: f32,
    pub sliding_window: Option<usize>,
    pub input_layernorm: Vec<f32>,                    // [hidden_size]
    pub q_proj: Vec<f32>,                             // [num_heads * head_dim, hidden_size]
    pub k_proj: Vec<f32>,                             // [num_kv_heads * head_dim, hidden_size]
    pub v_proj: Vec<f32>,                             // [num_kv_heads * head_dim, hidden_size]
    pub o_proj: Vec<f32>,                             // [hidden_size, num_heads * head_dim]
    pub q_norm: Option<Vec<f32>>,                     // [head_dim] (EmbeddingGemma2Attention)
    pub k_norm: Option<Vec<f32>>,                     // [head_dim] (EmbeddingGemma2Attention)
    pub post_attention_layernorm: Vec<f32>,           // [hidden_size]
    pub pre_feedforward_layernorm: Option<Vec<f32>>,  // [hidden_size]
    pub gate_proj: Vec<f32>,                          // [intermediate_size, hidden_size]
    pub up_proj: Vec<f32>,                            // [intermediate_size, hidden_size]
    pub down_proj: Vec<f32>,                          // [hidden_size, intermediate_size]
    pub post_feedforward_layernorm: Option<Vec<f32>>, // [hidden_size]
    pub ple_input_gate: Option<Vec<f32>>,             // [hidden_size, hidden_size]
    pub ple_projection: Option<Vec<f32>>,             // [hidden_size, hidden_size]
    pub ple_post_norm: Option<Vec<f32>>,              // [hidden_size]
    pub layer_scalar: f32,
}

/// Precomputed and pinned K/V cache for a static task instruction prefix across all layers.
#[derive(Debug, Clone)]
pub struct PrefixKVCache {
    pub prefix_tokens: Vec<u32>,
    /// Per-layer cached key states `[prefix_len * num_kv_heads * head_dim]` (with RoPE applied).
    pub k_cache: Vec<Vec<f32>>,
    /// Per-layer cached value states `[prefix_len * num_kv_heads * head_dim]`.
    pub v_cache: Vec<Vec<f32>>,
    /// Per-layer cached hidden states for accurate mean pooling across `[prefix; user_tokens]`.
    pub prefix_early_sum: Vec<f32>,
    pub prefix_final_sum: Vec<f32>,
}

/// Minimal zero-copy SafeTensors parser supporting `BF16`, `F16`, and `F32` tensors.
pub struct SafeTensorsView<'a> {
    data: &'a [u8],
    tensors: HashMap<String, TensorMeta>,
}

#[derive(Debug, Clone)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

impl<'a> SafeTensorsView<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("safetensors file too small (< 8 bytes)".into());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "safetensors header_len overflow".to_string())?;
        if bytes.len() < data_start {
            return Err("safetensors truncated header".into());
        }
        let root: serde_json::Value = serde_json::from_slice(&bytes[8..data_start])
            .map_err(|e| format!("invalid safetensors JSON header: {e}"))?;
        let obj = root
            .as_object()
            .ok_or_else(|| "safetensors header root must be a JSON object".to_string())?;

        let mut tensors = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("missing dtype for {name}"))?
                .to_string();
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing shape for {name}"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offsets = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing data_offsets for {name}"))?;
            if offsets.len() != 2 {
                return Err(format!("invalid data_offsets for {name}"));
            }
            let start = offsets[0].as_u64().unwrap_or(0) as usize;
            let end = offsets[1].as_u64().unwrap_or(0) as usize;
            tensors.insert(
                name.clone(),
                TensorMeta {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }

        Ok(Self {
            data: &bytes[data_start..],
            tensors,
        })
    }

    pub fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|m| m.shape.as_slice())
    }

    /// Decode a tensor (`F32`, `BF16`, or `F16`) into `Vec<f32>`.
    pub fn load_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor `{name}` in safetensors"))?;
        if meta.end > self.data.len() || meta.start > meta.end {
            return Err(format!("out-of-bounds offsets for tensor `{name}`"));
        }
        let raw = &self.data[meta.start..meta.end];
        let numel: usize = meta.shape.iter().product();
        match meta.dtype.as_str() {
            "F32" => {
                if raw.len() != numel * 4 {
                    return Err(format!("size mismatch for F32 tensor `{name}`"));
                }
                Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            "BF16" => {
                if raw.len() != numel * 2 {
                    return Err(format!("size mismatch for BF16 tensor `{name}`"));
                }
                Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect())
            }
            "F16" => {
                if raw.len() != numel * 2 {
                    return Err(format!("size mismatch for F16 tensor `{name}`"));
                }
                Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect())
            }
            other => Err(format!("unsupported dtype `{other}` for tensor `{name}`")),
        }
    }
}

/// Serialize a map of `(name, shape, &[f32])` into a `BF16` SafeTensors byte buffer.
/// Useful for converting/saving fused weights (`W_full`) and testing SafeTensors roundtrips.
pub fn serialize_safetensors_bf16(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let mut header_map = serde_json::Map::new();
    let mut offset = 0usize;
    for &(name, shape, data) in tensors {
        let nbytes = data.len() * 2;
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), serde_json::Value::String("BF16".into()));
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
        );
        entry.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(offset),
                serde_json::Value::from(offset + nbytes),
            ]),
        );
        header_map.insert(name.to_string(), serde_json::Value::Object(entry));
        offset += nbytes;
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let header_len = header_bytes.len() as u64;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &(_, _, data) in tensors {
        for &val in data {
            let b = bf16::from_f32(val).to_le_bytes();
            out.extend_from_slice(&b);
        }
    }
    out
}
