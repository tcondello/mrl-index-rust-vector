//! **mrl-index** — local-first bitplane-transposed vector retrieval engine.
//!
//! Architecture (v3.5):
//! - 4 KB `PaxBlock64` macro-blocks (64 B/vec) with progressive bitplane strata
//! - Vertical POPCNT-friendly scans + Cauchy–Schwarz pruning
//! - Zero full-precision L2 store on disk; JIT batch rerank from `passages.bin`
//! - Append-only ring buffer for 0 ms ingest visibility

#![allow(clippy::needless_range_loop)]

pub mod bench;
pub mod codec;
pub mod config;
pub mod embed;
pub mod index;
pub mod storage;

// Top-level module re-exports preserving flat paths (`mrl_index::block::*`, etc.).
pub use bench::{benchmark, passage_bench, retrieval_bench, usearchwiki, usearchwiki_e2e};
pub use codec::{block, eden, encoder, geometry, lowprec, quantize, rotate, scan, segment};
pub use embed::{gemma as gemma_embed, rerank};
pub use index::{delta, engine, ivf, live_ivf, pipeline, ring, stage2};
pub use storage::{corpus, passage};

pub use codec::block::{PaxBlock64, VectorId, BLOCK_BYTES, VECTORS_PER_BLOCK};
#[cfg(feature = "ablation")]
pub use codec::encoder::EdenDualEncoder;
pub use codec::encoder::{
    AugmentedEncoder, EdenPrefixEncoder, Encoder, FusedPackedEncoder, QuantizeEncoder,
};
pub use codec::geometry::SketchGeometry;
pub use codec::scan::{
    avx2_prefix_fastscan_available, set_force_scalar_prefix_scan, QueryPlan, ScanStats, ScoredHit,
    Shortlist,
};
pub use config::{
    EngineConfig, MidCodec, PassageCompression, PrefixCodec, ScanConfig, SlabResidency,
    Stage2IoMode, Stage2QuantMode, StrataDepth,
};
pub use embed::gemma::{Gemma2Config, Gemma2Embedder, PrefixKVCache};
pub use embed::hashing::HashingEmbedder;
pub use embed::rerank::{Embedder, PackedTokenBatch, QuerySession, RerankHit, UnifiedEmbedder};
pub use index::delta::{DeltaBuffer, DeltaError};
pub use index::engine::{EngineError, IndexEngine, QueryResult, QueryStats};
pub use index::ivf::IvfIndex;
pub use index::live_ivf::{CompactStats, LiveIvfError, LiveIvfIndex, QueryVectorResult};
pub use index::pipeline::{QueryPipeline, ScanPhase};
pub use index::stage2::{Stage2Bits, Stage2Meta, Stage2Store};
pub use storage::passage::{
    OwnedPackedTokenBatch, PassageIndexEntry, PassageManifest, PassageRecord, PassageStore,
};
