//! Embedders and JIT reranking (`Embedder` / `UnifiedEmbedder`, hashing demo, and local Gemma-2).

pub mod gemma;
pub mod hashing;
pub mod rerank;

pub use hashing::{dot, dot_768, dot_f16_768, dot_i8_768, tokenize_u16, HashingEmbedder};
