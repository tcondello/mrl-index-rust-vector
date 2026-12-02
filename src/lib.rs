//! **mrl-index** — local-first bitplane-transposed vector retrieval engine.
//!
//! Architecture (v3.5):
//! - 4 KB `PaxBlock64` macro-blocks (64 B/vec) with progressive bitplane strata
//! - Vertical POPCNT-friendly scans + Cauchy–Schwarz pruning
//! - Zero full-precision L2 store on disk; JIT batch rerank from `passages.bin`
//! - Append-only ring buffer for 0 ms ingest visibility

#![allow(clippy::needless_range_loop)]

pub mod benchmark;
pub mod block;
pub mod config;
pub mod corpus;
pub mod delta;
pub mod eden;
pub mod embed;
pub mod encoder;
pub mod engine;
pub mod gemma_embed;
pub mod geometry;
pub mod ivf;
pub mod live_ivf;
pub mod lowprec;
pub mod passage;
pub mod passage_bench;
pub mod pipeline;
pub mod quantize;
pub mod rerank;
pub mod retrieval_bench;
pub mod ring;
pub mod rotate;
pub mod rotation;
pub mod scan;
pub mod segment;
pub mod stage2;
pub mod usearchwiki;
pub mod usearchwiki_e2e;

pub use block::{PaxBlock64, VectorId, BLOCK_BYTES, VECTORS_PER_BLOCK};
pub use config::{
    EngineConfig, MidCodec, PassageCompression, PrefixCodec, ScanConfig, SlabResidency,
    Stage2IoMode, StrataDepth,
};
pub use delta::{DeltaBuffer, DeltaError};
pub use embed::HashingEmbedder;
#[cfg(feature = "ablation")]
pub use encoder::EdenDualEncoder;
pub use encoder::{
    AugmentedEncoder, EdenPrefixEncoder, Encoder, FusedPackedEncoder, QuantizeEncoder,
};
pub use engine::{EngineError, IndexEngine, QueryResult, QueryStats};
pub use gemma_embed::{Gemma2Config, Gemma2Embedder, PrefixKVCache};
pub use geometry::SketchGeometry;
pub use ivf::IvfIndex;
pub use live_ivf::{CompactStats, LiveIvfError, LiveIvfIndex, QueryVectorResult};
pub use passage::{
    OwnedPackedTokenBatch, PassageIndexEntry, PassageManifest, PassageRecord, PassageStore,
};
pub use pipeline::{QueryPipeline, ScanPhase};
pub use rerank::{Embedder, PackedTokenBatch, QuerySession, RerankHit, UnifiedEmbedder};
pub use rotation::{
    auto_stage2_dims_from_singular_values, auto_stage2_dims_from_variances, OrthogonalRotation,
    RotationMeta, AUTO_RANK_VARIANCE_THRESHOLD,
};
pub use scan::{
    avx2_prefix_fastscan_available, set_force_scalar_prefix_scan, QueryPlan, ScanStats, ScoredHit,
    Shortlist,
};
pub use stage2::{Stage2Bits, Stage2Fp16Store, Stage2Meta, Stage2QuantMode, Stage2Store};
