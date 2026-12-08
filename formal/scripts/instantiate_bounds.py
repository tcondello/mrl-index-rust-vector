#!/usr/bin/env python3
"""Numerically instantiate all 6 Lean 4 theorem families against real mrl-index spectra and benchmarks."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ENWIKI = REPO / "bench_indexes" / "enwiki_gemma2_mrl"


def load_rotation(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic, ver, rows, cols = struct.unpack("<4sIII", raw[:16])
    assert magic == b"OROT", f"bad magic {magic}"
    mat = np.frombuffer(raw[16:], dtype=np.float32).reshape(rows, cols)
    return mat


def main() -> None:
    results: dict = {}

    # 1. Orthogonal Isometry & Spectral Truncation (Module 1)
    rot_path = ENWIKI / "rotation.f32"
    q_path = ENWIKI / "eval" / "query_embeddings.bin"
    s2_path = ENWIKI / "stage2.bin"

    if rot_path.is_file() and q_path.is_file():
        Q = load_rotation(rot_path).astype(np.float64)
        qtq_err = float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[1]))))

        q_raw = np.fromfile(q_path, dtype=np.float32).reshape(-1, 768).astype(np.float64)
        q_rot = q_raw @ Q.T

        # Verify inner product preservation on real Wikipedia queries
        ip_raw = q_raw @ q_raw.T
        ip_rot = q_rot @ q_rot.T
        max_ip_err = float(np.max(np.abs(ip_raw - ip_rot)))

        # Band energy distribution in rotated Gemma-2 space
        band_energy = {
            "prefix_0_64": float(np.mean(np.sum(q_rot[:, :64] ** 2, axis=1))),
            "mid_64_192": float(np.mean(np.sum(q_rot[:, 64:192] ** 2, axis=1))),
            "tail_192_512": float(np.mean(np.sum(q_rot[:, 192:512] ** 2, axis=1))),
            "null_512_768": float(np.mean(np.sum(q_rot[:, 512:768] ** 2, axis=1))),
        }
        tot_e = sum(band_energy.values())
        band_frac = {k: v / tot_e for k, v in band_energy.items()}

        # Real Stage-2 Int8 sample rows (first 10,000 rows of 6.41M enwiki stage2.bin)
        with open(s2_path, "rb") as f:
            hdr = f.read(64)
            _magic, _ver, n_s2, d2, bits, bpv = struct.unpack("<IIQIII", hdr[:28])
            sample_n = min(10_000, n_s2)
            buf = f.read(sample_n * bpv)
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(sample_n, bpv)
        # Header per row: f16 min (2B) + f16 scale (2B); codes = 512 u8
        mins = np.frombuffer(arr[:, :2].tobytes(), dtype=np.float16).astype(np.float64)
        scales = np.frombuffer(arr[:, 2:4].tobytes(), dtype=np.float16).astype(np.float64)
        ranges = scales * 255.0
        mean_R = float(np.mean(ranges))
        p95_R = float(np.percentile(ranges, 95))

        mean_q_l1 = float(np.mean(np.sum(np.abs(q_rot[:, :d2]), axis=1)))
        mean_q_l2 = float(np.mean(np.linalg.norm(q_rot[:, :d2], axis=1)))

        # Module 3 bounds: Int8 vs Int4
        int8_l1_bound = (mean_R / (2.0 * 255.0)) * mean_q_l1
        int4_l1_bound = (mean_R / (2.0 * 15.0)) * mean_q_l1
        int8_l2_bound = (mean_R / (2.0 * 255.0)) * math.sqrt(d2) * mean_q_l2
        int4_l2_bound = (mean_R / (2.0 * 15.0)) * math.sqrt(d2) * mean_q_l2
        # RMS (zero-mean uniform quantization residual std = delta / sqrt(12))
        int8_rms_err = (mean_R / (255.0 * math.sqrt(12.0))) * mean_q_l2
        int4_rms_err = (mean_R / (15.0 * math.sqrt(12.0))) * mean_q_l2

        results["module1_isometry_and_truncation"] = {
            "matrix_shape": list(Q.shape),
            "max_qtq_minus_I": qtq_err,
            "max_query_ip_error": max_ip_err,
            "band_energy_fraction_rotated_gemma2": band_frac,
            "tail_512_768_energy_fraction": band_frac["null_512_768"],
            "tail_512_768_sqrt_bound": math.sqrt(band_frac["null_512_768"]),
        }
        results["module3_stage2_quantization"] = {
            "stage2_dims": int(d2),
            "bytes_per_vec": int(bpv),
            "sample_rows": int(sample_n),
            "mean_vector_range_R": mean_R,
            "p95_vector_range_R": p95_R,
            "mean_query_l1_norm_512": mean_q_l1,
            "mean_query_l2_norm_512": mean_q_l2,
            "int8_worst_l1_ip_bound": int8_l1_bound,
            "int4_worst_l1_ip_bound": int4_l1_bound,
            "int8_worst_l2_ip_bound": int8_l2_bound,
            "int4_worst_l2_ip_bound": int4_l2_bound,
            "int8_rms_ip_error": int8_rms_err,
            "int4_rms_ip_error": int4_rms_err,
            "exact_int4_to_int8_ratio": int4_l1_bound / int8_l1_bound,
            "exact_variance_ratio": (int4_l1_bound / int8_l1_bound) ** 2,
        }

        # Module 5: Reverse Water-Filling MRL vs Isotropic distortion gain
        # 3 orthogonal active bands in rotated Gemma-2 (0..64, 64..192, 192..512)
        # Per-dimension average variance in each band:
        v_bands = np.array([
            band_frac["prefix_0_64"] / 64.0,
            band_frac["mid_64_192"] / 128.0,
            band_frac["tail_192_512"] / 320.0,
        ])
        # Expand to 512 active dimensions (normalized to sum to 1)
        per_dim = np.concatenate([
            np.full(64, v_bands[0]),
            np.full(128, v_bands[1]),
            np.full(320, v_bands[2]),
        ])
        per_dim /= np.sum(per_dim)
        gm_mrl = float(np.exp(np.mean(np.log(per_dim))))
        gm_iso = 1.0 / len(per_dim)
        results["module5_bit_allocation"] = {
            "active_dims": len(per_dim),
            "per_dim_var_prefix_0_64": float(v_bands[0]),
            "per_dim_var_mid_64_192": float(v_bands[1]),
            "per_dim_var_tail_192_512": float(v_bands[2]),
            "prefix_to_tail_variance_ratio": float(v_bands[0] / v_bands[2]),
            "geom_mean_mrl": gm_mrl,
            "geom_mean_isotropic": gm_iso,
            "mrl_distortion_floor_ratio_vs_isotropic": gm_mrl / gm_iso,
            "mrl_distortion_reduction_pct": 100.0 * (1.0 - gm_mrl / gm_iso),
        }

    # Module 2: Tail-Fold Shrinkage (B = 9 blocks of 64 dims in 192..768)
    B = 9
    # Unit-SNR baseline (S^2 = V_cross = 1): w* = 1/B = 0.111
    # High-SNR tail (S^2 / V_cross = 2.0) + 1-bit quantization noise (V_q / S^2 = pi/2 - 1 ≈ 0.5708):
    # w*(noiseless, SNR=2) = 2 / (2 + 8) = 0.200; with 1-bit noise (pi/2 - 1) on folded signal:
    snr_vals = {}
    for label, snr in [("unit_snr_1", 1.0), ("moderate_snr_2", 2.0), ("high_snr_4", 4.0)]:
        w_noiseless = snr / (snr + (B - 1))
        # 1-bit sign quantization adds ~(pi/2 - 1) ≈ 0.5708 relative variance per unit signal+noise
        w_1bit = snr / (snr + (B - 1) + 0.5708 * (snr + (B - 1)))
        mse_w1 = (B - 1) / snr
        mse_wopt = ((1 - w_noiseless) ** 2) + (w_noiseless ** 2) * (B - 1) / snr
        snr_vals[label] = {
            "w_star_noiseless": w_noiseless,
            "w_star_with_1bit_noise": w_1bit,
            "mse_ratio_w1_over_wopt": mse_w1 / mse_wopt,
        }
    results["module2_tail_fold_shrinkage"] = {
        "B_blocks": B,
        "inv_sqrt_B": 1.0 / math.sqrt(B),
        "locked_default_stratum4_weight": 0.20,
        "regimes": snr_vals,
    }

    # Module 6: Footprint Scaling (1M, 6.41M, 37M, 61.55M)
    scales_table = {}
    for name, N in [("1M_msmarco", 1_000_000), ("6.41M_enwiki", 6_407_418),
                    ("37M_fineweb", 37_000_000), ("61.55M_usearchwiki", 61_550_000)]:
        pax_gib = (64 * N) / (1024**3)
        f32_gib = (4 * 768 * N) / (1024**3)
        s2_512_gib = (516 * N) / (1024**3)
        s2_768_gib = (772 * N) / (1024**3)
        scales_table[name] = {
            "N": N,
            "paxblock64_ram_gib": round(pax_gib, 3),
            "f32_flat_ram_gib": round(f32_gib, 2),
            "ram_compression_ratio": 48,
            "stage2_int8_512_disk_gib": round(s2_512_gib, 2),
            "stage2_int8_768_disk_gib": round(s2_768_gib, 2),
            "nvme_io_savings_pct": round(100.0 * (1.0 - 516.0 / 772.0), 2),
        }
    results["module6_footprint_scaling"] = scales_table

    out_path = REPO / "formal" / "scripts" / "instantiated_bounds.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
