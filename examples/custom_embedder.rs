//! Plugging a custom modality-agnostic `VectorEmbedder` into `MrlDatabase`.

use std::sync::Arc;

use mrl_index::block::source;
use mrl_index::{DbError, EmbedInput, HashingEmbedder, MrlDatabase, SearchOpts, VectorEmbedder};

struct DemoMultimodalEmbedder {
    text_encoder: HashingEmbedder,
}

impl VectorEmbedder for DemoMultimodalEmbedder {
    fn dims(&self) -> usize {
        self.text_encoder.dims()
    }

    fn name(&self) -> &str {
        "demo-multimodal-embedder"
    }

    fn embed_query(&self, input: &EmbedInput<'_>) -> Result<Vec<f32>, DbError> {
        self.embed_doc(input)
    }

    fn embed_doc(&self, input: &EmbedInput<'_>) -> Result<Vec<f32>, DbError> {
        match input {
            EmbedInput::Text(s) => self.text_encoder.embed_doc(&EmbedInput::Text(s)),
            EmbedInput::ImageBytes(bytes) => {
                // Replace with SigLIP 2 / Jina v5.1 Omni vision tower in production
                let tag = format!(
                    "image_bytes_len_{}_first_{}",
                    bytes.len(),
                    bytes.first().copied().unwrap_or(0)
                );
                self.text_encoder.embed_doc(&EmbedInput::Text(&tag))
            }
            _ => Err(DbError::Embedder("unsupported modality in demo".into())),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let dims = 256;
    let embedder: Arc<dyn VectorEmbedder> = Arc::new(DemoMultimodalEmbedder {
        text_encoder: HashingEmbedder::new(dims),
    });

    let docs: Vec<String> = (0..32)
        .map(|i| format!("local vector database document #{i}"))
        .collect();
    let mut flat = Vec::with_capacity(docs.len() * dims);
    for d in &docs {
        flat.extend_from_slice(&embedder.embed_doc(&EmbedInput::Text(d))?);
    }

    let mut db =
        MrlDatabase::build_from_slice(dir.path(), &flat, docs.len(), dims, Some(&docs), Some(16))?
            .with_embedder(embedder)?;

    let id = db.add_input(
        &EmbedInput::Text("embedded rust vector search with FSST passages"),
        Some("embedded rust vector search with FSST passages"),
        100,
        source::DOC,
    )?;

    let res = db.search_input(
        &EmbedInput::Text("embedded rust vector search with FSST passages"),
        SearchOpts::default(),
    )?;
    println!(
        "Matched inserted id={id} -> top hit id={} text={:?}",
        res.hits[0].id, res.hits[0].text
    );
    Ok(())
}
