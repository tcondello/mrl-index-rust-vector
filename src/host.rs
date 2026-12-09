//! Host capability auto-detection and runtime profile resolution.
//!
//! Replaces manual platform/profile bookkeeping with compile- and runtime-checked
//! hardware inspection (`SIMD`, logical CPUs, physical RAM, Linux `io_uring` kernel support)
//! and deterministic config-file / environment-variable overrides.

use crate::config::Stage2IoMode;
use serde::{Deserialize, Serialize};

/// Active FastScan / vector SIMD backend detected on the current machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimdBackend {
    /// `x86_64` with runtime-verified AVX2 + FMA.
    Avx2Fma,
    /// `aarch64` NEON (baseline on 64-bit ARM).
    Neon,
    /// Portable scalar fallback.
    Scalar,
}

impl SimdBackend {
    /// Detect the best SIMD backend supported by the current CPU.
    #[inline]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return Self::Avx2Fma;
            }
            Self::Scalar
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::Neon
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Scalar
        }
    }
}

/// Runtime hardware & OS capabilities probed on the current machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCapabilities {
    /// Operating system (`std::env::consts::OS`, e.g. `"linux"`, `"macos"`).
    pub os: String,
    /// CPU architecture (`std::env::consts::ARCH`, e.g. `"x86_64"`, `"aarch64"`).
    pub arch: String,
    /// Active SIMD backend for `PaxBlock64` v2 FastScan and Stage-2 kernels.
    pub simd: SimdBackend,
    /// Logical CPU count available to this process.
    pub logical_cpus: usize,
    /// Total physical RAM in bytes, if detectable on this platform.
    pub total_ram_bytes: Option<u64>,
    /// Whether Linux `io_uring` submission rings can be created in this environment.
    pub io_uring_available: bool,
}

impl HostCapabilities {
    /// Probe the current host once. Safe and fast (no disk writes, no allocations beyond strings).
    pub fn detect() -> Self {
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            simd: SimdBackend::detect(),
            logical_cpus: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            total_ram_bytes: detect_total_ram_bytes(),
            io_uring_available: probe_io_uring_available(),
        }
    }

    /// Recommend a [`Stage2IoMode`] for this host given an optional Stage-2 file size in bytes.
    ///
    /// - Keeps the locked portable default [`Stage2IoMode::ParallelPread`] whenever Stage-2 fits
    ///   comfortably within half of host RAM (warm working-set regime), on non-Linux hosts, or
    ///   when `stage2_bytes` is unknown.
    /// - Selects [`Stage2IoMode::IoUring`] automatically only on Linux when `io_uring` is kernel-
    ///   accessible **and** `stage2_bytes` exceeds half of physical RAM (cold / NVMe-bound regime).
    pub fn recommended_stage2_io_mode(&self, stage2_bytes: Option<u64>) -> Stage2IoMode {
        if self.io_uring_available {
            if let (Some(s2), Some(ram)) = (stage2_bytes, self.total_ram_bytes) {
                if s2 > ram / 2 {
                    return Stage2IoMode::IoUring;
                }
            }
        }
        Stage2IoMode::ParallelPread
    }
}

/// Parse a [`Stage2IoMode`] from an env var / CLI string (case-insensitive).
pub fn parse_stage2_io_mode(raw: &str) -> Result<Stage2IoMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "parallel_pread" | "parallel-pread" | "pread" => Ok(Stage2IoMode::ParallelPread),
        "io_uring" | "io-uring" | "iouring" => Ok(Stage2IoMode::IoUring),
        "mmap" => Ok(Stage2IoMode::Mmap),
        "mmap_prefault" | "mmap-prefault" => Ok(Stage2IoMode::MmapPrefault),
        "auto" => Ok(Stage2IoMode::Auto),
        other => Err(format!(
            "invalid Stage2IoMode '{other}' (expected parallel_pread, io_uring, mmap, mmap_prefault, or auto)"
        )),
    }
}

/// Parse `MemTotal:` (in KiB) from Linux `/proc/meminfo` contents into bytes.
#[allow(dead_code)]
pub(crate) fn parse_proc_meminfo_bytes(contents: &str) -> Option<u64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

fn detect_total_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_proc_meminfo_bytes(&contents)
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

fn probe_io_uring_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        io_uring::IoUring::new(2).is_ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_host_capabilities_is_sane() {
        let caps = HostCapabilities::detect();
        assert!(!caps.os.is_empty());
        assert!(!caps.arch.is_empty());
        assert!(caps.logical_cpus >= 1);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(caps.simd, SimdBackend::Neon);
        #[cfg(not(target_os = "linux"))]
        assert!(!caps.io_uring_available);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        assert!(caps.total_ram_bytes.unwrap_or(0) > 0);
    }

    #[test]
    fn parse_proc_meminfo_extracts_bytes() {
        let sample = "MemTotal:       16384000 kB\nMemFree:         123456 kB\n";
        assert_eq!(
            parse_proc_meminfo_bytes(sample),
            Some(16_384_000_u64 * 1024)
        );
        assert_eq!(parse_proc_meminfo_bytes("MemFree: 100 kB\n"), None);
    }

    #[test]
    fn recommended_stage2_io_mode_switches_only_for_linux_cold_nvme() {
        let linux_uring = HostCapabilities {
            os: "linux".into(),
            arch: "x86_64".into(),
            simd: SimdBackend::Avx2Fma,
            logical_cpus: 4,
            total_ram_bytes: Some(8 * 1024 * 1024 * 1024), // 8 GiB
            io_uring_available: true,
        };
        // Unknown size -> locked default ParallelPread
        assert_eq!(
            linux_uring.recommended_stage2_io_mode(None),
            Stage2IoMode::ParallelPread
        );
        // Fits comfortably in RAM (<= 4 GiB) -> ParallelPread (best warm p50)
        assert_eq!(
            linux_uring.recommended_stage2_io_mode(Some(3 * 1024 * 1024 * 1024)),
            Stage2IoMode::ParallelPread
        );
        // Exceeds half of RAM (> 4 GiB) -> IoUring (cold NVMe regime)
        assert_eq!(
            linux_uring.recommended_stage2_io_mode(Some(5 * 1024 * 1024 * 1024)),
            Stage2IoMode::IoUring
        );

        // Non-Linux or restricted Linux without io_uring -> always ParallelPread
        let macos = HostCapabilities {
            os: "macos".into(),
            arch: "aarch64".into(),
            simd: SimdBackend::Neon,
            logical_cpus: 12,
            total_ram_bytes: Some(8 * 1024 * 1024 * 1024),
            io_uring_available: false,
        };
        assert_eq!(
            macos.recommended_stage2_io_mode(Some(16 * 1024 * 1024 * 1024)),
            Stage2IoMode::ParallelPread
        );
    }

    #[test]
    fn parse_stage2_io_mode_variants() {
        assert_eq!(
            parse_stage2_io_mode("Parallel_Pread").unwrap(),
            Stage2IoMode::ParallelPread
        );
        assert_eq!(
            parse_stage2_io_mode("io_uring").unwrap(),
            Stage2IoMode::IoUring
        );
        assert_eq!(
            parse_stage2_io_mode("io-uring").unwrap(),
            Stage2IoMode::IoUring
        );
        assert_eq!(
            parse_stage2_io_mode("mmap_prefault").unwrap(),
            Stage2IoMode::MmapPrefault
        );
        assert!(parse_stage2_io_mode("unknown").is_err());
    }
}
