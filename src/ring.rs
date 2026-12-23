//! Append-only ingestion ring buffer with 64-vector flush (spec §1, §5).
//!
//! Step 4: pending vectors may carry optional `fp16` / `int8` copies for
//! bandwidth-light exact search before PaxBlock flush.

use half::f16;

use crate::block::{source, PaxBlock64, VECTORS_PER_BLOCK};
use crate::eden::EdenFit;
use crate::embed::dot;
use crate::encoder::encode_pending_embeddings_eden;
use crate::lowprec::{Int8Vec768, EMBED_DIMS_768};

#[derive(Debug, Clone)]
pub struct PendingVector {
    pub passage_id: u64,
    pub embedding: Vec<f32>,
    /// Optional `[f16; 768]` mirror for low-bandwidth ring search (Step 4).
    pub embedding_f16: Option<Box<[f16; EMBED_DIMS_768]>>,
    /// Optional symmetric int8 mirror (`codes` + scale).
    pub embedding_i8: Option<Box<Int8Vec768>>,
    pub timestamp: u32,
    pub source: u32,
    pub text: String,
}

impl PendingVector {
    pub fn new(
        passage_id: u64,
        embedding: Vec<f32>,
        timestamp: u32,
        source: u32,
        text: String,
    ) -> Self {
        Self {
            passage_id,
            embedding,
            embedding_f16: None,
            embedding_i8: None,
            timestamp,
            source,
            text,
        }
    }
}

#[derive(Debug)]
pub struct RingBuffer {
    capacity: usize,
    /// Hot unflushed vectors (queryable with 0 ms build latency).
    pub(crate) pending: Vec<PendingVector>,
}

impl RingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(VECTORS_PER_BLOCK),
            pending: Vec::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Instant availability: vector is queryable from the hot ring before flush.
    ///
    /// When `eden` is `Some`, flushed PaxBlocks use EDEN-prod on the MRL prefix.
    pub fn push(&mut self, item: PendingVector, eden: Option<&EdenFit>) -> Option<PaxBlock64> {
        self.pending.push(item);
        if self.pending.len() >= VECTORS_PER_BLOCK {
            Some(self.flush_block(eden))
        } else {
            None
        }
    }

    /// Force-flush a partial block (pads with tombstones).
    pub fn flush_partial(&mut self, eden: Option<&EdenFit>) -> Option<PaxBlock64> {
        if self.pending.is_empty() {
            None
        } else {
            Some(self.flush_block(eden))
        }
    }

    fn flush_block(&mut self, eden: Option<&EdenFit>) -> PaxBlock64 {
        let take = self.pending.len().min(VECTORS_PER_BLOCK);
        let batch: Vec<PendingVector> = self.pending.drain(..take).collect();
        let refs: Vec<&[f32]> = batch.iter().map(|p| p.embedding.as_slice()).collect();
        let timestamps: Vec<u32> = batch.iter().map(|p| p.timestamp).collect();
        let sources: Vec<u32> = batch
            .iter()
            .map(|p| if p.source == 0 { source::DOC } else { p.source })
            .collect();
        encode_pending_embeddings_eden(&refs, &timestamps, &sources, eden)
    }

    /// Brute-force scan of unflushed embeddings (exact dots) for 0 ms build latency.
    pub fn search_exact(&self, query: &[f32], top_k: usize) -> Vec<(usize, f32, &PendingVector)> {
        self.search_exact_filtered(query, top_k, None, None, None)
    }

    /// Brute-force scan of unflushed embeddings with optional temporal and `source_mask` filter.
    pub fn search_exact_filtered(
        &self,
        query: &[f32],
        top_k: usize,
        time_lo: Option<u32>,
        time_hi: Option<u32>,
        source_mask: Option<u32>,
    ) -> Vec<(usize, f32, &PendingVector)> {
        let mut scored: Vec<(usize, f32, &PendingVector)> = self
            .pending
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                if let Some(lo) = time_lo {
                    if p.timestamp < lo {
                        return false;
                    }
                }
                if let Some(hi) = time_hi {
                    if p.timestamp > hi {
                        return false;
                    }
                }
                if let Some(mask) = source_mask {
                    let src = if p.source == 0 { source::DOC } else { p.source };
                    if mask != 0 && (src & mask) == 0 {
                        return false;
                    }
                }
                true
            })
            .map(|(i, p)| (i, dot(&p.embedding, query), p))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_exact_filtered_honors_time_and_source() {
        let mut ring = RingBuffer::new(16);
        let q = vec![1.0f32, 0.0, 0.0, 0.0];
        ring.push(
            PendingVector {
                passage_id: 1,
                text: "old code".into(),
                embedding: q.clone(),
                embedding_f16: None,
                embedding_i8: None,
                timestamp: 100,
                source: source::CODE,
            },
            None,
        );
        ring.push(
            PendingVector {
                passage_id: 2,
                text: "new doc".into(),
                embedding: q.clone(),
                embedding_f16: None,
                embedding_i8: None,
                timestamp: 200,
                source: source::DOC,
            },
            None,
        );
        ring.push(
            PendingVector {
                passage_id: 3,
                text: "future code".into(),
                embedding: q.clone(),
                embedding_f16: None,
                embedding_i8: None,
                timestamp: 300,
                source: source::CODE,
            },
            None,
        );

        let hits = ring.search_exact_filtered(&q, 10, Some(150), Some(250), None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].2.passage_id, 2);

        let code_hits = ring.search_exact_filtered(&q, 10, None, None, Some(source::CODE));
        assert_eq!(code_hits.len(), 2);
        assert!(code_hits.iter().all(|h| h.2.source == source::CODE));
    }
}
