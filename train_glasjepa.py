"""Minimal, self-contained PyTorch reproduction of GLaS-JEPA (arXiv:2609.37798).

Single-file reference implementation of the exact model, masking, masked-MSE JEPA
objective, and Fig. 3b Shuffled Marginal SIGReg used in our Bengali speech SSL
experiments. Designed to be read top-to-bottom in a few minutes.

Usage (two loss-scaling regimes tested):
  # 1. Paper-weighted sum-over-D (0.99 * sum_D + 0.01 * SIGReg) — collapsed to rank 1 at bs=64
  python train_glasjepa.py --manifest train.jsonl --sum-over-dim --jepa-weight 0.99 --sigreg-weight 0.01

  # 2. Balanced mean-over-D (0.90 * mean_D + 0.10 * SIGReg) — non-collapsing (eff_rank ~ 76.5)
  python train_glasjepa.py --manifest train.jsonl --jepa-weight 0.90 --sigreg-weight 0.10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

SAMPLE_RATE = 16000
SEG_SAMPLES = 64000  # 4.0s @ 16 kHz -> exact 200 frames @ 50 Hz


# ---------------------------------------------------------------------------
# 1. Acoustic Frontend: 80-bin Log-Mel (25ms win, 5ms hop -> 200 Hz)
#    + per-utterance CMVN + stride-4 Conv1d subsampler -> exact 50 Hz
# ---------------------------------------------------------------------------


class ExactStridedConv1d(nn.Conv1d):
    """Strided Conv1d with centered padding and exact ceil(L / stride) output length."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k, s = self.kernel_size[0], self.stride[0]
        extra = (s - (x.size(-1) % s)) % s
        pad_total = max(k - s, 0)
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l + extra
        if pad_l > 0 or pad_r > 0:
            x = F.pad(x, (pad_l, pad_r))
        return super().forward(x)


class LogMelFrontend(nn.Module):
    def __init__(self, sample_rate: int = 16000, n_mels: int = 80):
        super().__init__()
        self.hop_length = 80  # 5 ms -> 200 Hz
        self.mel_eps = 1e-5
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            win_length=400,  # 25 ms
            hop_length=self.hop_length,
            n_mels=n_mels,
            power=2.0,
            center=True,
        )
        # 2x stride-2 conv -> total stride 4 (200 Hz -> 50 Hz)
        self.net = nn.Sequential(
            ExactStridedConv1d(n_mels, 256, kernel_size=5, stride=2, padding=0),
            nn.GroupNorm(num_groups=4, num_channels=256),
            nn.GELU(),
            ExactStridedConv1d(256, 512, kernel_size=5, stride=2, padding=0),
            nn.GroupNorm(num_groups=4, num_channels=512),
            nn.GELU(),
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: (B, 1, L) -> (B, 512, T_50hz)
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            x = wav.squeeze(1).float()
            mel = self.melspec(x)
            t_mel = max(1, math.ceil(x.size(-1) / self.hop_length))
            mel = mel[..., :t_mel]
            h = torch.log(mel.clamp_min(0.0) + self.mel_eps)
            # Per-utterance per-bin mean + global scalar std CMVN
            h_c = h - h.mean(dim=-1, keepdim=True)
            std = h_c.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-5)
            h = h_c / std
        return self.net(h.to(dtype=wav.dtype))


# ---------------------------------------------------------------------------
# 2. Backbone: 8-Layer Pre-Norm Macaron Conformer with RoPE + [MASK] Token
# ---------------------------------------------------------------------------


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, T: int, device: torch.device, dtype: torch.dtype):
        t = torch.arange(T, device=device, dtype=torch.float32)
        freqs = torch.einsum("t,f->tf", t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    cos, sin = cos[None, None, :, :], sin[None, None, :, :]
    return (q * cos) + (_rot_half(q) * sin), (k * cos) + (_rot_half(k) * sin)


class MultiHeadSelfAttentionRotary(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.rotary = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cos, sin = self.rotary(T, q.device, q.dtype)
        q, k = apply_rotary(q, k, cos, sin)
        y = F.scaled_dot_product_attention(
            q.to(v.dtype), k.to(v.dtype), v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).contiguous().view(B, T, D))


class ConformerLayer(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        num_heads: int = 6,
        ff_dim: int = 1536,
        kernel_size: int = 31,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_ff1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttentionRotary(d_model, num_heads, dropout)
        self.norm_conv = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model)
        self.conv_ln = nn.LayerNorm(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm_ff2 = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.norm_final = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        x = x + self.attn(self.norm_attn(x))
        c = F.glu(self.pw1(self.norm_conv(x).transpose(1, 2)), dim=1)
        c = self.conv_ln(self.dw(c).transpose(1, 2)).transpose(1, 2)
        x = x + self.pw2(F.silu(c)).transpose(1, 2)
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.norm_final(x)


class GLaSJEPAModel(nn.Module):
    """LogMelFrontend + 8-layer Conformer (d=384) + Linear Projector (384 -> 128)."""

    def __init__(self, d_model: int = 384, n_layers: int = 8, proj_dim: int = 128):
        super().__init__()
        self.frontend = LogMelFrontend()
        self.in_proj = nn.Conv1d(512, d_model, kernel_size=1)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.layers = nn.ModuleList([ConformerLayer(d_model=d_model) for _ in range(n_layers)])
        self.projector = nn.Linear(d_model, proj_dim)

    def forward(self, wav: torch.Tensor, frame_mask: torch.Tensor | None = None):
        h0 = self.frontend(wav)  # (B, 512, T)
        x = self.in_proj(h0).transpose(1, 2)  # (B, T, D)
        if frame_mask is not None:
            m = frame_mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            x = x * (1.0 - m) + self.mask_token.to(dtype=x.dtype) * m
        for layer in self.layers:
            x = layer(x)
        z = x.transpose(1, 2)  # (B, D, T)
        p = self.projector(x).transpose(1, 2)  # (B, P, T)
        return z, p


# ---------------------------------------------------------------------------
# 3. Fig. 3b Shuffled Marginal SIGReg (Epps-Pulley Univariate Characteristic Test)
# ---------------------------------------------------------------------------


class EppsPulley(nn.Module):
    """Algorithm 1 univariate Gaussianity test (symmetric integration grid)."""

    def __init__(self, t_max: float = 3.0, n_points: int = 17):
        super().__init__()
        t = torch.linspace(-t_max, t_max, n_points, dtype=torch.float32)
        dt = (2.0 * t_max) / (n_points - 1)
        weights = torch.full((n_points,), dt, dtype=torch.float32)
        weights[0] = dt / 2.0
        weights[-1] = dt / 2.0
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., N, M)
        n_samples = x.size(-2)
        x_t = x.unsqueeze(-1) * self.t
        err = (torch.cos(x_t).mean(-3) - self.phi).square() + torch.sin(x_t).mean(-3).square()
        return (err @ self.weights) * n_samples


class ShuffledMarginalSIGReg(nn.Module):
    """Randomly projects (N, D) onto M unit directions and applies Epps-Pulley
    over random shuffled groups of size `group_size` (GLaS-JEPA Fig. 3b)."""

    def __init__(self, num_slices: int = 256, t_max: float = 3.0, n_points: int = 17, group_size: int = 64):
        super().__init__()
        self.epps_pulley = EppsPulley(t_max=t_max, n_points=n_points)
        self.num_slices = num_slices
        self.group_size = group_size

    def forward(self, z_flat: torch.Tensor, step: int) -> torch.Tensor:
        # z_flat: (B * T, D)
        with torch.amp.autocast(device_type=z_flat.device.type, enabled=False):
            x = z_flat.float()
            gen = torch.Generator(device=x.device).manual_seed(int(step))
            A = torch.randn(x.size(-1), self.num_slices, device=x.device, dtype=torch.float32, generator=gen)
            A = A / A.norm(p=2, dim=0, keepdim=True)
            sliced = x @ A  # (N, M)

            n_groups = sliced.size(0) // self.group_size
            n_use = n_groups * self.group_size
            perm = torch.randperm(sliced.size(0), device=x.device, generator=gen)[:n_use]
            grouped = sliced[perm].view(n_groups, self.group_size, self.num_slices)
            return self.epps_pulley(grouped).mean()


# ---------------------------------------------------------------------------
# 4. Masking & Diagnostics
# ---------------------------------------------------------------------------


def make_span_masks(batch_size: int, num_frames: int, ratio: float = 0.50, span_frames: int = 10) -> torch.Tensor:
    """Contiguous 10-frame (200 ms @ 50 Hz) span masks targeting 50% coverage (min_gap=0)."""
    masks = torch.zeros((batch_size, num_frames), dtype=torch.float32)
    target = max(1, int(round(num_frames * ratio)))
    for b in range(batch_size):
        covered, attempts = 0, 0
        while covered < target and attempts < target * 4:
            start = random.randint(0, num_frames - span_frames)
            before = int(masks[b, start : start + span_frames].sum().item())
            masks[b, start : start + span_frames] = 1.0
            covered += span_frames - before
            attempts += 1
    return masks


@torch.no_grad()
def compute_diagnostics(z_global: torch.Tensor) -> tuple[float, float]:
    """Compute effective rank (exp entropy of singular values) and lag-3 temporal cosine corr."""
    # z_global: (B, D, T)
    a, b = z_global[:, :, :-3], z_global[:, :, 3:]
    lag3_corr = float(F.cosine_similarity(a, b, dim=1).mean().item())
    zf = z_global.permute(0, 2, 1).reshape(-1, z_global.size(1)).float()
    zf = zf[:4096] - zf[:4096].mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(zf)
    p = (sv.square() / sv.square().sum().clamp_min(1e-12)).clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * p.log()).sum()).item())
    return eff_rank, lag3_corr


# ---------------------------------------------------------------------------
# 5. Minimal Audio Manifest Loader & Training Loop
# ---------------------------------------------------------------------------


def load_manifest(manifest_path: Path) -> list[str]:
    paths: list[str] = []
    base = manifest_path.parent
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            p = row.get("audio_filepath") or row.get("path") or row["audio_path"]
            paths.append(p if os.path.isabs(p) else str(base / p))
    return paths


def sample_batch(paths: list[str], batch_size: int, rng: np.random.Generator):
    wavs = np.zeros((batch_size, 1, SEG_SAMPLES), dtype=np.float32)
    valid = np.zeros((batch_size, 200), dtype=np.float32)
    for b, idx in enumerate(rng.integers(0, len(paths), size=batch_size)):
        x, sr = sf.read(paths[idx], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        if sr != SAMPLE_RATE:
            x = torchaudio.functional.resample(torch.from_numpy(x).unsqueeze(0), sr, SAMPLE_RATE).squeeze(0).numpy()
        if len(x) >= SEG_SAMPLES:
            st = int(rng.integers(0, len(x) - SEG_SAMPLES + 1))
            wavs[b, 0] = x[st : st + SEG_SAMPLES]
            valid[b, :] = 1.0
        else:
            wavs[b, 0, : len(x)] = x
            valid[b, : min(200, max(1, len(x) // 320))] = 1.0
    local_mask = make_span_masks(batch_size, 200, ratio=0.50, span_frames=10)
    return torch.from_numpy(wavs), local_mask, torch.from_numpy(valid)


def main() -> None:
    p = argparse.ArgumentParser(description="Minimal GLaS-JEPA reproduction")
    p.add_argument("--manifest", type=Path, required=True, help="JSONL manifest with audio_filepath")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--jepa-weight", type=float, default=0.90)
    p.add_argument("--sigreg-weight", type=float, default=0.10)
    p.add_argument("--sum-over-dim", action="store_true", help="Sum MSE over D=128 instead of mean over D")
    p.add_argument("--t-max", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths = load_manifest(args.manifest)
    model = GLaSJEPAModel(d_model=384, n_layers=8, proj_dim=128).to(device)
    sigreg = ShuffledMarginalSIGReg(num_slices=256, t_max=args.t_max, n_points=17, group_size=args.batch_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-3)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} | clips: {len(paths):,} | device: {device}")
    print(f"Loss: {args.jepa_weight} * l_jepa({'sum_D' if args.sum_over_dim else 'mean_D'}) + {args.sigreg_weight} * l_sig(group={args.batch_size})")

    zeros_mask = torch.zeros((args.batch_size, 200), dtype=torch.float32, device=device)
    model.train()

    for step in range(1, args.max_steps + 1):
        # Linear warmup -> cosine decay to 5% of peak LR
        if step <= args.warmup_steps:
            lr = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        for pg in opt.param_groups:
            pg["lr"] = lr

        wav, local_mask, valid = sample_batch(paths, args.batch_size, rng)
        wav, local_mask, valid = wav.to(device), local_mask.to(device), valid.to(device)
        enc_mask = torch.cat((zeros_mask, local_mask), dim=0)  # (2B, 200)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z_cat, p_cat = model(torch.cat((wav, wav), dim=0), frame_mask=enc_mask)

        # Compute JEPA + SIGReg strictly in FP32
        p32 = p_cat.float()
        p_g, p_l = p32[: args.batch_size], p32[args.batch_size :]

        mask_valid = local_mask * valid
        diff_sq = (p_l - p_g.detach()).square()
        diff_sq = diff_sq.sum(dim=1) if args.sum_over_dim else diff_sq.mean(dim=1)
        l_jepa = (diff_sq * mask_valid).sum() / mask_valid.sum().clamp_min(1.0)

        # Fig. 3b Shuffled Marginal SIGReg on global views only
        sig_flat = p_g.permute(2, 0, 1).reshape(-1, p_g.size(1))  # (200 * B, 128)
        l_sig = sigreg(sig_flat, step=step)

        loss = args.jepa_weight * l_jepa + args.sigreg_weight * l_sig
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        opt.step()

        if step == 1 or step % 250 == 0:
            eff_rank, lag3 = compute_diagnostics(z_cat[: args.batch_size].detach())
            print(
                f"[step {step:5d}/{args.max_steps}] loss={loss.item():.4f} "
                f"jepa={l_jepa.item():.4f} sig={l_sig.item():.3f} "
                f"eff_rank={eff_rank:.1f} lag3={lag3:.3f} lr={lr:.2e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
