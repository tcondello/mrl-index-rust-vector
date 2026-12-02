//! Dataset-specific loaders and end-to-end benchmark harnesses for `mrl-index`.
//!
//! Kept decoupled from the core `mrl_index` library crate so downstream Rust
//! users and Python bindings only compile the pure vector search engine.

#![allow(clippy::needless_range_loop)]

pub mod benchmark;
pub mod corpus;
pub mod passage_bench;
pub mod retrieval_bench;
pub mod usearchwiki;
pub mod usearchwiki_e2e;
