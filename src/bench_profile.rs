//! Locked **pub-compare** defaults for mrl-index vs FAISS / other vector DBs.
//!
//! `EngineConfig::default()` remains the conservative product/runtime default
//! (no IVF, Stage-2 off, `shortlist=256`). When publishing retrieval accuracy or
//! latency against external systems, use [`PubCompareProfile`] / [`MRL_DEFAULT`]
//! instead — that is the configuration the numbers refer to.
//!
//! See `benchmarking/SKILL.md` §4 and `benchmarking/default_profile.json`.

use serde::{Deserialize, Serialize};

use crate::config::{EngineConfig, PrefixCodec, Stage2IoMode, StrataDepth};
use crate::stage2::Stage2QuantMode;

/// Scale-specific IVF list count for the locked pub-compare index build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PubCompareScale {
    /// MS MARCO / Gemma2 @ 1M — `nlist = 1024` (e-means).
    MsMarco1m,
    /// USearchWiki / nomic @ 61.55M — `nlist = 16384` (o-means).
    UsearchWiki61m,
}

impl PubCompareScale {
    pub fn nlist(self) -> usize {
        match self {
            Self::MsMarco1m => 1024,
            Self::UsearchWiki61m => 16_384,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::MsMarco1m => "msmarco-1m",
            Self::UsearchWiki61m => "usearchwiki-61.55m",
        }
    }
}

/// Named pub-compare profile. The headline default is [`MRL_DEFAULT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PubCompareProfile {
    /// Stable id used in reports (`mrl-default`, `mrl-default-cold`, …).
    pub id: &'static str,
    pub scale: PubCompareScale,
    pub nprobe: usize,
    pub shortlist: usize,
    /// Stage-2 funnel (`stage2_top_k`). Must be ≥ 100 when reporting R@100.
    pub funnel: usize,
    pub stage2: bool,
    pub stage2_bits: u8,
    pub cold: bool,
}

impl PubCompareProfile {
    pub fn nlist(self) -> usize {
        self.scale.nlist()
    }

    pub fn stage2_io(self) -> Stage2IoMode {
        if !self.stage2 {
            return Stage2IoMode::Auto;
        }
        if self.cold {
            Stage2IoMode::ParallelPread
        } else {
            // Force warm mmap even when stage2.bin ≫ Auto threshold (~2 GiB).
            Stage2IoMode::MmapPrefault
        }
    }

    pub fn stage2_quant_mode(self) -> Stage2QuantMode {
        // Pub-compare builds use residual Stage-2 (64..768) @ 4-bit.
        Stage2QuantMode::Residual4Bit
    }

    /// Build an [`EngineConfig`] for this profile (768-d production geometry).
    pub fn engine_config(self) -> EngineConfig {
        EngineConfig {
            strata_depth: StrataDepth::Full64b,
            shortlist_cand: self.shortlist,
            embed_dims: 768,
            mrl_prefix: 64,
            final_top_k: 10,
            prefix_codec: PrefixCodec::EdenProd,
            ivf_nlist: Some(self.nlist()),
            ivf_nprobe: Some(self.nprobe),
            stage2_rerank: self.stage2,
            stage2_top_k: self.funnel,
            stage2_bits: self.stage2_bits,
            stage2_io_mode: self.stage2_io(),
            stage2_quant_mode: self.stage2_quant_mode(),
            ..EngineConfig::default()
        }
    }

    pub fn report_label(self) -> String {
        if !self.stage2 {
            return format!(
                "{} (stage1, np{}, sl{})",
                self.id, self.nprobe, self.shortlist
            );
        }
        let io = if self.cold { "cold_pread" } else { "warm" };
        format!(
            "{} (np{}, sl{}→{}, {}, res4)",
            self.id, self.nprobe, self.shortlist, self.funnel, io
        )
    }
}

/// Headline default when benchmarking mrl-index against other vector DBs.
///
/// Two-stage Residual4Bit, warm mmap, `nprobe=128`, `shortlist=1024`,
/// `funnel=256`, 4-bit, Full64b strata, EDEN prefix, 1T.
///
/// Scale selects only `nlist` (1024 @ 1M, 16384 @ 61M).
pub const MRL_DEFAULT: PubCompareProfile = PubCompareProfile {
    id: "mrl-default",
    scale: PubCompareScale::UsearchWiki61m,
    nprobe: 128,
    shortlist: 1024,
    funnel: 256,
    stage2: true,
    stage2_bits: 4,
    cold: false,
};

/// Same as [`MRL_DEFAULT`] but for MS MARCO 1M (`nlist=1024`).
pub const MRL_DEFAULT_1M: PubCompareProfile = PubCompareProfile {
    id: "mrl-default",
    scale: PubCompareScale::MsMarco1m,
    nprobe: 128,
    shortlist: 1024,
    funnel: 256,
    stage2: true,
    stage2_bits: 4,
    cold: false,
};

/// Cold I/O companion (same recall knobs; `ParallelPread`).
pub const MRL_DEFAULT_COLD: PubCompareProfile = PubCompareProfile {
    id: "mrl-default-cold",
    scale: PubCompareScale::UsearchWiki61m,
    nprobe: 128,
    shortlist: 1024,
    funnel: 256,
    stage2: true,
    stage2_bits: 4,
    cold: true,
};

/// Stage-1-only ablation (not the headline DB-compare claim).
pub const MRL_STAGE1: PubCompareProfile = PubCompareProfile {
    id: "mrl-stage1",
    scale: PubCompareScale::UsearchWiki61m,
    nprobe: 128,
    shortlist: 1024,
    funnel: 1024,
    stage2: false,
    stage2_bits: 4,
    cold: false,
};

/// Standard cell set for USearchWiki e2e: headline default + cold + stage1 ablation
/// + a cheaper `nprobe=64` sensitivity cell.
pub fn usearchwiki_pub_compare_cells() -> Vec<(PubCompareProfile, &'static str)> {
    let warm64 = PubCompareProfile {
        id: "mrl-default-np64",
        scale: PubCompareScale::UsearchWiki61m,
        nprobe: 64,
        shortlist: 1024,
        funnel: 256,
        stage2: true,
        stage2_bits: 4,
        cold: false,
    };
    vec![
        (MRL_DEFAULT, "mrl_default_warm_np128_sl1024"),
        (warm64, "mrl_default_warm_np64_sl1024"),
        (MRL_DEFAULT_COLD, "mrl_default_cold_np128_sl1024"),
        (MRL_STAGE1, "mrl_stage1_np128_sl1024"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrl_default_engine_config_validates() {
        let cfg = MRL_DEFAULT.engine_config();
        cfg.validate().unwrap();
        assert_eq!(cfg.ivf_nlist, Some(16_384));
        assert_eq!(cfg.ivf_nprobe, Some(128));
        assert_eq!(cfg.shortlist_cand, 1024);
        assert_eq!(cfg.stage2_top_k, 256);
        assert!(cfg.stage2_rerank);
        assert_eq!(cfg.stage2_quant_mode, Stage2QuantMode::Residual4Bit);
        assert_eq!(cfg.stage2_io_mode, Stage2IoMode::MmapPrefault);
    }

    #[test]
    fn mrl_default_1m_uses_nlist_1024() {
        let cfg = MRL_DEFAULT_1M.engine_config();
        cfg.validate().unwrap();
        assert_eq!(cfg.ivf_nlist, Some(1024));
        assert_eq!(cfg.stage2_top_k, 256);
    }

    #[test]
    fn funnel_meets_r100_floor() {
        assert!(MRL_DEFAULT.funnel >= 100);
        assert!(MRL_DEFAULT_1M.funnel >= 100);
    }
}
