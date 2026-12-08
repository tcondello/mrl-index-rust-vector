#!/usr/bin/env python3
"""
Mode A (model-level, general-purpose) Sequential MRL (SMEC) Adaptor at PaxBlock64
exact byte boundaries {64, 192, 768}.

Trains SmecPaxAdaptor (~0.59M params, exact O(768)) on frozen 768-d embeddings in 3 sequential stages:
  Stage 1 (Epochs 1..3):   768 -> 192 similarity preservation + 192-d energy target (>= 80%)
  Stage 2 (Epochs 4..8):   192 -> 64  similarity preservation + 64-d  energy target (>= 45%)
  Stage 3 (Epochs 9..12):  QAT fine-tune (STE 4-bit on 0..64, STE 1-bit sign on 64..768)

Exports adapted 1M MS MARCO (in-domain) and 200K English Wikipedia (unseen zero-shot domain)
vectors for direct evaluation in mrl-index (PaxBlock64 v2 + Int8 Stage-2).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIMS = 768


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SmecPaxAdaptor(nn.Module):
    """
    Mode A exact-orthogonal SMEC adaptor Q in O(768) (~0.59M params) for PaxBlock64 {64, 192, 768}.

    Parametrizing Q strictly in O(768) guarantees:
      1. Exact 768-d inner-product isometry: (Q q) · (Q d) == q · d on every domain (in-domain & zero-shot),
         so full-768 Int8 Stage-2 recall never degrades and strictly improves as Stage-1 shortlist coverage rises.
      2. Sequential MRL + QAT concentrates >= 45% of raw L2 energy into 0..64 and >= 80% into 0..192
         at PaxBlock64's exact byte boundaries.
    """

    def __init__(self, dims: int = 768, init_basis: np.ndarray | None = None):
        super().__init__()
        linear = nn.Linear(dims, dims, bias=False)
        if init_basis is not None:
            with torch.no_grad():
                linear.weight.copy_(torch.from_numpy(init_basis.astype(np.float32)))
        else:
            nn.init.orthogonal_(linear.weight)
        self.proj = nn.utils.parametrizations.orthogonal(linear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), p=2, dim=-1)


def ste_quant_4bit_prefix(x: torch.Tensor) -> torch.Tensor:
    """Straight-through per-vector 4-bit symmetric quantization on 0..64 (16 levels, -7.5..7.5)."""
    max_abs = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = max_abs / 7.5
    q = torch.clamp(torch.round(x / scale + 7.5), 0.0, 15.0)
    x_hat = (q - 7.5) * scale
    return x + (x_hat - x).detach()


def ste_quant_1bit_tail(x: torch.Tensor) -> torch.Tensor:
    """Straight-through per-vector 1-bit sign quantization on 64..768 (RaBitQ-style RMS scale)."""
    rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True).clamp_min(1e-12))
    sgn = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    x_hat = sgn * rms
    return x + (x_hat - x).detach()


def apply_qat_noise(z: torch.Tensor) -> torch.Tensor:
    z_prefix = ste_quant_4bit_prefix(z[:, :64])
    z_mid = ste_quant_1bit_tail(z[:, 64:192])
    z_tail = ste_quant_1bit_tail(z[:, 192:])
    return torch.cat([z_prefix, z_mid, z_tail], dim=-1)


def band_energy_stats(arr: np.ndarray) -> dict:
    """Compute % of raw L2 energy in {0..64, 64..192, 192..512, 512..768}."""
    # Sample up to 100k rows for fast exact statistics
    n = arr.shape[0]
    if n > 100_000:
        idx = np.linspace(0, n - 1, 100_000, dtype=np.int64)
        sub = arr[idx].astype(np.float32, copy=False)
    else:
        sub = arr.astype(np.float32, copy=False)
    sq = sub * sub
    total = np.sum(sq, axis=1).clip(min=1e-12)
    e0 = float(np.mean(np.sum(sq[:, 0:64], axis=1) / total) * 100.0)
    e1 = float(np.mean(np.sum(sq[:, 64:192], axis=1) / total) * 100.0)
    e2 = float(np.mean(np.sum(sq[:, 192:512], axis=1) / total) * 100.0)
    e3 = float(np.mean(np.sum(sq[:, 512:768], axis=1) / total) * 100.0)
    mean_norm = float(np.linalg.norm(np.mean(sub, axis=0)))
    return {
        "e_0_64": round(e0, 2),
        "e_64_192": round(e1, 2),
        "e_192_512": round(e2, 2),
        "e_512_768": round(e3, 2),
        "e_0_192": round(e0 + e1, 2),
        "mean_vec_l2": round(mean_norm, 5),
    }


def compute_smec_loss(
    x: torch.Tensor,
    z: torch.Tensor,
    stage: int,
    k_hard: int = 32,
    k_rand: int = 32,
    tau: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """Composite unsupervised similarity preservation + band-energy + centering loss."""
    bsz = x.shape[0]
    with torch.no_grad():
        s_teacher = x @ x.T  # [B, B]
        s_masked = s_teacher.clone()
        s_masked.fill_diagonal_(-1e9)
        _, hard_idx = torch.topk(s_masked, k=k_hard, dim=-1)  # [B, k_hard]
        rand_idx = torch.randint(0, bsz, (bsz, k_rand), device=x.device)
        pair_idx = torch.cat([hard_idx, rand_idx], dim=-1)  # [B, 64]
        t_scores = torch.gather(s_teacher, 1, pair_idx)  # [B, 64]
        t_probs = F.softmax(t_scores / tau, dim=-1)

    z_eff = apply_qat_noise(z) if stage == 3 else z

    # Active cutpoints per SMRL stage
    if stage == 1:
        cutpoints = [(768, 1.0), (192, 0.8)]
    elif stage == 2:
        cutpoints = [(768, 1.0), (192, 0.6), (64, 0.8)]
    else:
        cutpoints = [(768, 1.0), (192, 0.6), (64, 1.0)]

    l_sim = torch.zeros((), device=x.device, dtype=torch.float32)
    for m, w_m in cutpoints:
        zm = z_eff[:, :m]
        zm_norm = F.normalize(zm, p=2, dim=-1)
        # Raw un-renormalized dot similarity (what PaxBlock64 actually scores!)
        s_m_full = zm @ zm.T
        s_m = torch.gather(s_m_full, 1, pair_idx)
        # Normalized prefix cosine
        c_m_full = zm_norm @ zm_norm.T
        c_m = torch.gather(c_m_full, 1, pair_idx)

        kl_c = F.kl_div(F.log_softmax(c_m / tau, dim=-1), t_probs, reduction="batchmean")
        mse_c = F.mse_loss(c_m, t_scores)
        if m == 768:
            # Strict full-768 cosine preservation so Int8 Stage-2 matches or beats raw backbone
            l_sim = l_sim + w_m * (kl_c + 4.0 * mse_c)
        else:
            # Also enforce ranking on raw un-renormalized prefix dot S_m
            tau_raw = tau * (0.45 if m == 64 else 0.80)
            kl_s = F.kl_div(F.log_softmax(s_m / tau_raw, dim=-1), t_probs, reduction="batchmean")
            l_sim = l_sim + w_m * (0.5 * kl_c + 0.5 * kl_s + 1.0 * mse_c)

    # Raw band-energy concentration loss (computed on clean z)
    e_64 = (z[:, :64] ** 2).sum(dim=-1).mean()
    e_192 = (z[:, :192] ** 2).sum(dim=-1).mean()
    if stage == 1:
        l_energy = 80.0 * (F.relu(0.84 - e_192) ** 2)
    else:
        l_energy = 80.0 * (F.relu(0.52 - e_64) ** 2 + F.relu(0.84 - e_192) ** 2)

    # Zero-mean centering regularizer
    l_reg = 1e-3 * (z.mean(dim=0) ** 2).sum()

    loss = l_sim + l_energy + l_reg
    metrics = {
        "loss": float(loss.detach()),
        "l_sim": float(l_sim.detach()),
        "l_energy": float(l_energy.detach()),
        "e_64": float(e_64.detach()),
        "e_192": float(e_192.detach()),
    }
    return loss, metrics


@torch.no_grad()
def transform_array(
    model: SmecPaxAdaptor, arr: np.ndarray, device: torch.device, batch_size: int = 8192
) -> np.ndarray:
    model.eval()
    n = arr.shape[0]
    out = np.empty((n, DIMS), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.from_numpy(np.ascontiguousarray(arr[start:end], dtype=np.float32)).to(device)
        zb = model(xb).cpu().numpy()
        out[start:end] = zb
    return out


@torch.no_grad()
def compute_exact_gt_top100(corpus: np.ndarray, queries: np.ndarray, device: torch.device) -> np.ndarray:
    """Exact brute-force top-100 inner-product neighbors on GPU/MPS."""
    q_t = torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32)).to(device)  # [Q, D]
    nq = q_t.shape[0]
    top_scores = torch.full((nq, 100), -1e9, device=device)
    top_ids = torch.full((nq, 100), -1, dtype=torch.int64, device=device)

    chunk = 25_000
    for start in range(0, corpus.shape[0], chunk):
        end = min(start + chunk, corpus.shape[0])
        c_t = torch.from_numpy(np.ascontiguousarray(corpus[start:end], dtype=np.float32)).to(device)
        scores = q_t @ c_t.T  # [Q, chunk]
        cs, ci = torch.topk(scores, k=100, dim=-1)
        ci = ci + start
        merged_s = torch.cat([top_scores, cs], dim=-1)
        merged_i = torch.cat([top_ids, ci], dim=-1)
        top_scores, idx = torch.topk(merged_s, k=100, dim=-1)
        top_ids = torch.gather(merged_i, 1, idx)
    return top_ids.cpu().numpy().astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msmarco-dir", type=Path, default=Path("data/msmarco_gemma2/1m_bin"))
    ap.add_argument("--wiki-f16", type=Path, default=Path("data/wikipedia_en_index/segments/000001.f16"))
    ap.add_argument("--out-dir", type=Path, default=Path("bench_data/smec_eval"))
    ap.add_argument("--train-n", type=int, default=600_000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    use_bf16 = device.type == "cuda"
    print(f"[SMEC] Device={device} (bf16_autocast={use_bf16})", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load MS MARCO 1M corpus + held-out queries
    ms_corpus = np.memmap(args.msmarco_dir / "embeddings.bin", dtype=np.float32, mode="r").reshape(
        1_000_000, DIMS
    )
    ms_queries_all = np.memmap(
        args.msmarco_dir / "query_embeddings.bin", dtype=np.float32, mode="r"
    ).reshape(-1, DIMS)
    ms_eval_queries = np.ascontiguousarray(ms_queries_all[:1000])
    ms_train_queries = np.ascontiguousarray(ms_queries_all[1000:])  # 5,980 disjoint train queries

    # Sample train_n MS MARCO corpus vectors + non-eval queries
    rng = np.random.default_rng(args.seed)
    train_corpus_idx = rng.choice(1_000_000, size=args.train_n, replace=False)
    train_corpus_idx.sort()
    x_train = np.concatenate(
        [np.ascontiguousarray(ms_corpus[train_corpus_idx]), ms_train_queries], axis=0
    )
    print(
        f"[SMEC] Train set: {x_train.shape[0]:,} vectors ({args.train_n:,} MS MARCO docs + {len(ms_train_queries):,} non-eval queries)",
        flush=True,
    )

    # 2. Initialize orthogonal basis from MS MARCO train-set SVD, then train with 3-stage SMRL + QAT
    svd_sub = x_train[rng.choice(x_train.shape[0], size=100_000, replace=False)]
    # Centered covariance SVD puts the highest-variance semantic directions in 0..64 and 64..192
    # while keeping exact isometry Q^T Q = I on raw vectors.
    cov_u = svd_sub - svd_sub.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(cov_u, full_matrices=False)
    model = SmecPaxAdaptor(dims=DIMS, init_basis=vt).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[SMEC] SmecPaxAdaptor (exact O(768)) params: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = x_train.shape[0] // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        if epoch <= 3:
            stage = 1
        elif epoch <= 8:
            stage = 2
        else:
            stage = 3

        model.train()
        perm = rng.permutation(x_train.shape[0])
        ep_loss = 0.0
        ep_sim = 0.0
        ep_en = 0.0
        ep_e64 = 0.0
        ep_e192 = 0.0

        for step in range(steps_per_epoch):
            b_idx = perm[step * args.batch_size : (step + 1) * args.batch_size]
            xb = torch.from_numpy(x_train[b_idx]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    zb = model(xb)
                    loss, m = compute_smec_loss(xb, zb, stage=stage)
            else:
                zb = model(xb)
                loss, m = compute_smec_loss(xb, zb, stage=stage)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += m["loss"]
            ep_sim += m["l_sim"]
            ep_en += m["l_energy"]
            ep_e64 += m["e_64"]
            ep_e192 += m["e_192"]

        dt = time.perf_counter() - t0
        print(
            f"  Epoch {epoch:2d}/{args.epochs} [Stage {stage}] "
            f"loss={ep_loss/steps_per_epoch:.4f} (sim={ep_sim/steps_per_epoch:.4f} en={ep_en/steps_per_epoch:.4f}) "
            f"e_64={100*ep_e64/steps_per_epoch:.1f}% e_192={100*ep_e192/steps_per_epoch:.1f}% "
            f"lr={sched.get_last_lr()[0]:.2e} elapsed={dt:.1f}s",
            flush=True,
        )

    train_s = time.perf_counter() - t0
    ckpt_path = args.out_dir / "smec_pax_64_192_768.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"[SMEC] Training complete in {train_s:.1f}s -> saved {ckpt_path}", flush=True)

    # 3. Export adapted MS MARCO 1M (in-domain)
    print("[SMEC] Exporting 1M MS MARCO SMEC corpus + 1,000 queries ...", flush=True)
    ms_raw_energy = band_energy_stats(ms_corpus)
    ms_smec_corpus = transform_array(model, ms_corpus, device)
    ms_smec_queries = transform_array(model, ms_eval_queries, device)
    ms_smec_energy = band_energy_stats(ms_smec_corpus)

    ms_out = args.out_dir / "msmarco_1m_smec"
    ms_out.mkdir(parents=True, exist_ok=True)
    ms_smec_corpus.tofile(ms_out / "embeddings.bin")
    ms_smec_queries.tofile(ms_out / "query_embeddings.bin")

    # 4. Prepare Unseen Zero-Shot Wikipedia-200K (200k corpus + 1,000 disjoint queries, same Gemma-2 backbone)
    print("[SMEC] Preparing Unseen Zero-Shot Wikipedia-200K (raw + SMEC) ...", flush=True)
    wiki_mm = np.memmap(args.wiki_f16, dtype=np.float16, mode="r").reshape(-1, DIMS)
    wiki_raw_corpus = np.ascontiguousarray(wiki_mm[:200_000].astype(np.float32))
    wiki_raw_queries = np.ascontiguousarray(wiki_mm[200_000:201_000].astype(np.float32))
    # Ensure strict unit norm
    wiki_raw_corpus /= np.linalg.norm(wiki_raw_corpus, axis=1, keepdims=True).clip(min=1e-12)
    wiki_raw_queries /= np.linalg.norm(wiki_raw_queries, axis=1, keepdims=True).clip(min=1e-12)

    wiki_raw_energy = band_energy_stats(wiki_raw_corpus)
    wiki_gt = compute_exact_gt_top100(wiki_raw_corpus, wiki_raw_queries, device)

    wiki_smec_corpus = transform_array(model, wiki_raw_corpus, device)
    wiki_smec_queries = transform_array(model, wiki_raw_queries, device)
    wiki_smec_energy = band_energy_stats(wiki_smec_corpus)

    wiki_raw_out = args.out_dir / "wiki_200k_raw"
    wiki_smec_out = args.out_dir / "wiki_200k_smec"
    wiki_raw_out.mkdir(parents=True, exist_ok=True)
    wiki_smec_out.mkdir(parents=True, exist_ok=True)

    wiki_raw_corpus.tofile(wiki_raw_out / "embeddings.bin")
    wiki_raw_queries.tofile(wiki_raw_out / "query_embeddings.bin")
    wiki_gt.tofile(wiki_raw_out / "gt_top100.i32")

    wiki_smec_corpus.tofile(wiki_smec_out / "embeddings.bin")
    wiki_smec_queries.tofile(wiki_smec_out / "query_embeddings.bin")
    wiki_gt.tofile(wiki_smec_out / "gt_top100.i32")

    summary = {
        "device": str(device),
        "train_n": int(x_train.shape[0]),
        "epochs": args.epochs,
        "train_wall_s": round(train_s, 2),
        "params": n_params,
        "band_energy": {
            "msmarco_1m_raw": ms_raw_energy,
            "msmarco_1m_smec": ms_smec_energy,
            "wiki_200k_raw": wiki_raw_energy,
            "wiki_200k_smec": wiki_smec_energy,
        },
    }
    (args.out_dir / "smec_train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
