//! Exact single-stage Roaring-bitmap metadata filtering for `mrl-index`.
//!
//! Stores categorical fields as `HashMap<String, HashMap<MetadataValue, RoaringBitmap>>`
//! and numeric fields as sorted columnar `Vec<(i64, u32)>` arrays for `O(log N)` range
//! lookups. Compacted IVF metadata is keyed directly by physical slot (`block_idx * 64 + slot`)
//! so query evaluation never projects `logical_row_id -> physical_slot` at query time.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::Path;

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

const METADATA_MAGIC: [u8; 4] = *b"META";
const METADATA_VERSION: u32 = 1;
const METADATA_HEADER_BYTES: usize = 16;

/// Typed metadata attribute value.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetadataValue {
    Bool(bool),
    Int(i64),
    U32(u32),
    Str(String),
}

impl From<&str> for MetadataValue {
    fn from(s: &str) -> Self {
        Self::Str(s.to_string())
    }
}

impl From<String> for MetadataValue {
    fn from(s: String) -> Self {
        Self::Str(s)
    }
}

impl From<i64> for MetadataValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<u32> for MetadataValue {
    fn from(v: u32) -> Self {
        Self::U32(v)
    }
}

impl From<bool> for MetadataValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

/// Key-value metadata map for a single document.
pub type MetadataDoc = HashMap<String, MetadataValue>;

/// Composable boolean / range filter expression evaluated against a [`MetadataIndex`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterExpr {
    Eq {
        field: String,
        value: MetadataValue,
    },
    In {
        field: String,
        values: Vec<MetadataValue>,
    },
    Range {
        field: String,
        min: Option<i64>,
        max: Option<i64>,
    },
    And(Vec<FilterExpr>),
    Or(Vec<FilterExpr>),
    Not(Box<FilterExpr>),
}

impl FilterExpr {
    pub fn eq(field: impl Into<String>, value: impl Into<MetadataValue>) -> Self {
        Self::Eq {
            field: field.into(),
            value: value.into(),
        }
    }

    pub fn is_in(
        field: impl Into<String>,
        values: impl IntoIterator<Item = MetadataValue>,
    ) -> Self {
        Self::In {
            field: field.into(),
            values: values.into_iter().collect(),
        }
    }

    pub fn range(field: impl Into<String>, min: Option<i64>, max: Option<i64>) -> Self {
        Self::Range {
            field: field.into(),
            min,
            max,
        }
    }

    pub fn and(exprs: Vec<FilterExpr>) -> Self {
        Self::And(exprs)
    }

    pub fn or(exprs: Vec<FilterExpr>) -> Self {
        Self::Or(exprs)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn not(expr: FilterExpr) -> Self {
        Self::Not(Box::new(expr))
    }
}

/// Inverted Roaring-bitmap + sorted columnar numeric range metadata index.
#[derive(Debug, Clone, Default)]
pub struct MetadataIndex {
    /// Categorical/discrete inverted index: `field -> value -> RoaringBitmap`.
    pub categorical: HashMap<String, HashMap<MetadataValue, RoaringBitmap>>,
    /// Numeric range columns: `field -> sorted Vec<(value_i64, slot_or_id)>`.
    pub numeric_ranges: HashMap<String, Vec<(i64, u32)>>,
    /// Whether every `Vec` in `numeric_ranges` is currently sorted by `(value, id)`.
    numeric_sorted: bool,
}

impl MetadataIndex {
    pub fn new() -> Self {
        Self {
            categorical: HashMap::new(),
            numeric_ranges: HashMap::new(),
            numeric_sorted: true,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.categorical.is_empty() && self.numeric_ranges.is_empty()
    }

    /// Insert all `(field, value)` pairs for a document at `id` (physical slot for IVF tier,
    /// logical `row_id` for Delta tier).
    pub fn insert_doc(&mut self, id: u32, doc: &MetadataDoc) {
        for (field, val) in doc {
            self.categorical
                .entry(field.clone())
                .or_default()
                .entry(val.clone())
                .or_default()
                .insert(id);

            let num = match val {
                MetadataValue::Int(v) => Some(*v),
                MetadataValue::U32(v) => Some(*v as i64),
                _ => None,
            };
            if let Some(n) = num {
                let col = self.numeric_ranges.entry(field.clone()).or_default();
                if let Some(&(last_v, last_id)) = col.last() {
                    if (n, id) < (last_v, last_id) {
                        self.numeric_sorted = false;
                    }
                }
                col.push((n, id));
            }
        }
    }

    /// Sort all numeric range columns for `O(log N)` binary-search range queries.
    pub fn sort_ranges(&mut self) {
        if self.numeric_sorted {
            return;
        }
        for col in self.numeric_ranges.values_mut() {
            col.sort_unstable();
        }
        self.numeric_sorted = true;
    }

    /// Remove an ID/slot from all categorical bitmaps and numeric range columns.
    pub fn remove_id(&mut self, id: u32) {
        for val_map in self.categorical.values_mut() {
            for bm in val_map.values_mut() {
                bm.remove(id);
            }
        }
        for col in self.numeric_ranges.values_mut() {
            col.retain(|&(_, entry_id)| entry_id != id);
        }
    }

    /// Remap a logical-ID `MetadataIndex` into physical-slot space (`packed = block_idx * 64 + slot`)
    /// using `ivf.row_perm` (`row_perm[packed] = logical_id`).
    pub fn remap_by_row_perm(&self, row_perm: &[u32]) -> Self {
        let mut logical_to_phys: HashMap<u32, u32> = HashMap::with_capacity(row_perm.len());
        for (packed, &rid) in row_perm.iter().enumerate() {
            if rid != u32::MAX {
                logical_to_phys.insert(rid, packed as u32);
            }
        }
        self.remap_ids(&logical_to_phys)
    }

    /// Remap all IDs/slots according to `old_to_new`. Entries not present in `old_to_new` are dropped.
    pub fn remap_ids(&self, old_to_new: &HashMap<u32, u32>) -> Self {
        let mut out = Self::new();
        for (field, val_map) in &self.categorical {
            let out_val_map = out.categorical.entry(field.clone()).or_default();
            for (val, bm) in val_map {
                let mut new_bm = RoaringBitmap::new();
                for old_id in bm.iter() {
                    if let Some(&new_id) = old_to_new.get(&old_id) {
                        new_bm.insert(new_id);
                    }
                }
                if !new_bm.is_empty() {
                    out_val_map.insert(val.clone(), new_bm);
                }
            }
        }
        for (field, col) in &self.numeric_ranges {
            let mut new_col = Vec::with_capacity(col.len());
            for &(v, old_id) in col {
                if let Some(&new_id) = old_to_new.get(&old_id) {
                    new_col.push((v, new_id));
                }
            }
            if !new_col.is_empty() {
                new_col.sort_unstable();
                out.numeric_ranges.insert(field.clone(), new_col);
            }
        }
        out.numeric_sorted = true;
        out
    }

    /// Merge another `MetadataIndex` (in the same ID/slot space) into `self`.
    pub fn merge_from(&mut self, other: &Self) {
        for (field, val_map) in &other.categorical {
            let dst_map = self.categorical.entry(field.clone()).or_default();
            for (val, bm) in val_map {
                *dst_map.entry(val.clone()).or_default() |= bm;
            }
        }
        for (field, col) in &other.numeric_ranges {
            let dst_col = self.numeric_ranges.entry(field.clone()).or_default();
            dst_col.extend_from_slice(col);
            self.numeric_sorted = false;
        }
        self.sort_ranges();
    }

    fn lookup_eq(&self, field: &str, value: &MetadataValue) -> RoaringBitmap {
        let Some(val_map) = self.categorical.get(field) else {
            return RoaringBitmap::new();
        };
        if let Some(bm) = val_map.get(value) {
            return bm.clone();
        }
        // Allow seamless Int(i64) <-> U32(u32) matching for ergonomic JSON/Python filters.
        match value {
            MetadataValue::Int(v) => {
                if let Ok(u) = u32::try_from(*v) {
                    if let Some(bm) = val_map.get(&MetadataValue::U32(u)) {
                        return bm.clone();
                    }
                }
            }
            MetadataValue::U32(u) => {
                if let Some(bm) = val_map.get(&MetadataValue::Int(*u as i64)) {
                    return bm.clone();
                }
            }
            _ => {}
        }
        RoaringBitmap::new()
    }

    fn lookup_range(&self, field: &str, min: Option<i64>, max: Option<i64>) -> RoaringBitmap {
        let Some(col) = self.numeric_ranges.get(field) else {
            return RoaringBitmap::new();
        };
        let lo = min.unwrap_or(i64::MIN);
        let hi = max.unwrap_or(i64::MAX);
        if lo > hi {
            return RoaringBitmap::new();
        }
        let mut bm = RoaringBitmap::new();
        if self.numeric_sorted {
            let start = col.partition_point(|&(v, _)| v < lo);
            let end = col.partition_point(|&(v, _)| v <= hi);
            for &(_, id) in &col[start..end] {
                bm.insert(id);
            }
        } else {
            for &(v, id) in col {
                if v >= lo && v <= hi {
                    bm.insert(id);
                }
            }
        }
        bm
    }

    /// Evaluate a [`FilterExpr`] over the universe `0..universe_len`.
    pub fn evaluate(&self, expr: &FilterExpr, universe_len: u32) -> RoaringBitmap {
        match expr {
            FilterExpr::Eq { field, value } => self.lookup_eq(field, value),
            FilterExpr::In { field, values } => {
                let mut acc = RoaringBitmap::new();
                for v in values {
                    acc |= self.lookup_eq(field, v);
                }
                acc
            }
            FilterExpr::Range { field, min, max } => self.lookup_range(field, *min, *max),
            FilterExpr::And(exprs) => {
                if exprs.is_empty() {
                    let mut u = RoaringBitmap::new();
                    if universe_len > 0 {
                        u.insert_range(0..universe_len);
                    }
                    return u;
                }
                let mut acc = self.evaluate(&exprs[0], universe_len);
                for e in &exprs[1..] {
                    if acc.is_empty() {
                        break;
                    }
                    acc &= self.evaluate(e, universe_len);
                }
                acc
            }
            FilterExpr::Or(exprs) => {
                let mut acc = RoaringBitmap::new();
                for e in exprs {
                    acc |= self.evaluate(e, universe_len);
                }
                acc
            }
            FilterExpr::Not(inner) => {
                let mut u = RoaringBitmap::new();
                if universe_len > 0 {
                    u.insert_range(0..universe_len);
                }
                u -= self.evaluate(inner, universe_len);
                u
            }
        }
    }

    /// Atomically persist this index to `path` (`*.tmp` + `sync_all()` + `rename`)
    /// with a CRC32-verified binary header.
    pub fn save(&mut self, path: impl AsRef<Path>) -> std::io::Result<()> {
        self.sort_ranges();
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut payload = Vec::new();
        // Categorical fields
        write_u32(&mut payload, self.categorical.len() as u32);
        for (field, val_map) in &self.categorical {
            write_str(&mut payload, field);
            write_u32(&mut payload, val_map.len() as u32);
            for (val, bm) in val_map {
                write_value(&mut payload, val);
                let mut bm_bytes = Vec::with_capacity(bm.serialized_size());
                bm.serialize_into(&mut bm_bytes)?;
                write_u32(&mut payload, bm_bytes.len() as u32);
                payload.extend_from_slice(&bm_bytes);
            }
        }
        // Numeric range columns
        write_u32(&mut payload, self.numeric_ranges.len() as u32);
        for (field, col) in &self.numeric_ranges {
            write_str(&mut payload, field);
            write_u32(&mut payload, col.len() as u32);
            for &(v, id) in col {
                payload.extend_from_slice(&v.to_le_bytes());
                payload.extend_from_slice(&id.to_le_bytes());
            }
        }

        let crc = crc32fast::hash(&payload);
        let mut header = [0u8; METADATA_HEADER_BYTES];
        header[0..4].copy_from_slice(&METADATA_MAGIC);
        header[4..8].copy_from_slice(&METADATA_VERSION.to_le_bytes());
        header[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        header[12..16].copy_from_slice(&crc.to_le_bytes());

        let tmp_path = path.with_extension("bin.tmp");
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&header)?;
            f.write_all(&payload)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Load and CRC32-verify a binary `metadata.bin` file.
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let bytes = fs::read(path.as_ref())?;
        if bytes.len() < METADATA_HEADER_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "metadata.bin truncated header",
            ));
        }
        if bytes[0..4] != METADATA_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad metadata.bin magic",
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != METADATA_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported metadata.bin version {version}"),
            ));
        }
        let payload_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        if bytes.len() != METADATA_HEADER_BYTES + payload_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "metadata.bin size mismatch: got {}, expected {}",
                    bytes.len(),
                    METADATA_HEADER_BYTES + payload_len
                ),
            ));
        }
        let payload = &bytes[METADATA_HEADER_BYTES..];
        let actual_crc = crc32fast::hash(payload);
        if actual_crc != expected_crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "metadata.bin CRC32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
                ),
            ));
        }

        let mut cur = Cursor::new(payload);
        let mut idx = Self::new();

        let n_cat_fields = read_u32(&mut cur)? as usize;
        for _ in 0..n_cat_fields {
            let field = read_str(&mut cur)?;
            let n_vals = read_u32(&mut cur)? as usize;
            let mut val_map = HashMap::with_capacity(n_vals);
            for _ in 0..n_vals {
                let val = read_value(&mut cur)?;
                let bm_len = read_u32(&mut cur)? as usize;
                let pos = cur.position() as usize;
                let end = pos.checked_add(bm_len).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "bitmap length overflow")
                })?;
                if end > payload.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "truncated roaring bitmap in metadata.bin",
                    ));
                }
                let bm = RoaringBitmap::deserialize_from(&payload[pos..end])?;
                cur.set_position(end as u64);
                val_map.insert(val, bm);
            }
            idx.categorical.insert(field, val_map);
        }

        let n_num_fields = read_u32(&mut cur)? as usize;
        for _ in 0..n_num_fields {
            let field = read_str(&mut cur)?;
            let n_entries = read_u32(&mut cur)? as usize;
            let mut col = Vec::with_capacity(n_entries);
            for _ in 0..n_entries {
                let mut b8 = [0u8; 8];
                cur.read_exact(&mut b8)?;
                let mut b4 = [0u8; 4];
                cur.read_exact(&mut b4)?;
                col.push((i64::from_le_bytes(b8), u32::from_le_bytes(b4)));
            }
            idx.numeric_ranges.insert(field, col);
        }
        idx.numeric_sorted = true;
        Ok(idx)
    }
}

/// Extract the 64-bit active slot mask for `block_idx` (`slots [block_idx*64 .. block_idx*64 + 64)`)
/// from a physical-slot [`RoaringBitmap`].
#[inline]
pub fn block_mask_u64(phys_bitmap: &RoaringBitmap, block_idx: u32) -> u64 {
    let Some(start) = block_idx.checked_mul(64) else {
        return 0;
    };
    let end = start.saturating_add(64);
    let mut mask = 0u64;
    for slot in phys_bitmap.range(start..end) {
        mask |= 1u64 << (slot - start);
    }
    mask
}

/// Single-pass iterator grouping consecutive physical slots in `phys_bitmap` by `block_idx = slot >> 6`.
pub struct BlockMaskIter<'a> {
    inner: std::iter::Peekable<roaring::bitmap::Iter<'a>>,
}

impl Iterator for BlockMaskIter<'_> {
    type Item = (u32, u64);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let first = self.inner.next()?;
        let block_idx = first >> 6;
        let mut mask = 1u64 << (first & 63);
        while let Some(&slot) = self.inner.peek() {
            if (slot >> 6) != block_idx {
                break;
            }
            let _ = self.inner.next();
            mask |= 1u64 << (slot & 63);
        }
        Some((block_idx, mask))
    }
}

/// Iterate `(block_idx, active_mask_u64)` pairs across a physical-slot [`RoaringBitmap`]
/// in a single linear pass (for Regime B IVF bypass).
#[inline]
pub fn iter_block_masks(phys_bitmap: &RoaringBitmap) -> BlockMaskIter<'_> {
    BlockMaskIter {
        inner: phys_bitmap.iter().peekable(),
    }
}

/// Count how many distinct 64-vector `PaxBlock64` blocks have at least one matching slot.
#[inline]
pub fn count_matching_blocks(phys_bitmap: &RoaringBitmap) -> usize {
    iter_block_masks(phys_bitmap).count()
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    write_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn write_value(out: &mut Vec<u8>, val: &MetadataValue) {
    match val {
        MetadataValue::Str(s) => {
            out.push(0);
            write_str(out, s);
        }
        MetadataValue::Int(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::U32(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::Bool(b) => {
            out.push(3);
            out.push(u8::from(*b));
        }
    }
}

fn read_u32(cur: &mut Cursor<&[u8]>) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    cur.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_str(cur: &mut Cursor<&[u8]>) -> std::io::Result<String> {
    let len = read_u32(cur)? as usize;
    let mut buf = vec![0u8; len];
    cur.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

fn read_value(cur: &mut Cursor<&[u8]>) -> std::io::Result<MetadataValue> {
    let mut tag = [0u8; 1];
    cur.read_exact(&mut tag)?;
    match tag[0] {
        0 => Ok(MetadataValue::Str(read_str(cur)?)),
        1 => {
            let mut b = [0u8; 8];
            cur.read_exact(&mut b)?;
            Ok(MetadataValue::Int(i64::from_le_bytes(b)))
        }
        2 => {
            let mut b = [0u8; 4];
            cur.read_exact(&mut b)?;
            Ok(MetadataValue::U32(u32::from_le_bytes(b)))
        }
        3 => {
            let mut b = [0u8; 1];
            cur.read_exact(&mut b)?;
            Ok(MetadataValue::Bool(b[0] != 0))
        }
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid MetadataValue tag {other}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_expr_eval_and_binary_roundtrip() {
        let mut idx = MetadataIndex::new();
        for i in 0..100u32 {
            let mut doc = MetadataDoc::new();
            doc.insert(
                "cat".into(),
                MetadataValue::Str(if i % 3 == 0 { "a" } else { "b" }.into()),
            );
            doc.insert("year".into(), MetadataValue::Int(2020 + (i % 6) as i64));
            doc.insert("active".into(), MetadataValue::Bool(i % 2 == 0));
            idx.insert_doc(i, &doc);
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.bin");
        idx.save(&path).unwrap();
        let loaded = MetadataIndex::load(&path).unwrap();

        let expr = FilterExpr::and(vec![
            FilterExpr::eq("cat", "a"),
            FilterExpr::range("year", Some(2022), Some(2024)),
            FilterExpr::not(FilterExpr::eq("active", false)),
        ]);
        let bm = loaded.evaluate(&expr, 100);
        let expected: Vec<u32> = (0..100u32)
            .filter(|&i| {
                i % 3 == 0 && (2022..=2024).contains(&(2020 + (i % 6) as i64)) && i % 2 == 0
            })
            .collect();
        let actual: Vec<u32> = bm.iter().collect();
        assert_eq!(actual, expected);

        // Verify block_mask_u64 and iter_block_masks agree bit-for-bit.
        let mut by_iter = HashMap::new();
        for (bi, m) in iter_block_masks(&bm) {
            by_iter.insert(bi, m);
            assert_eq!(m, block_mask_u64(&bm, bi));
        }
        for bi in 0..4u32 {
            assert_eq!(
                by_iter.get(&bi).copied().unwrap_or(0),
                block_mask_u64(&bm, bi)
            );
        }
    }
}
