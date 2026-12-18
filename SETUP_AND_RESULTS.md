# GLaS-JEPA Reproduction Setup, Hyperparameters, Evaluation & Findings

This document summarizes our reproduction of **GLaS-JEPA** (`arXiv:2609.37798`) on Bengali speech, including the exact dataset, architecture, hyperparameters, evaluation protocol, observed failure modes, and baseline comparisons.

The complete, self-contained training implementation is in [`train_glasjepa.py`](./train_glasjepa.py).

---

## 1. Dataset & Preprocessing

- **Source Corpus:** [Bengali.AI Speech Recognition](https://www.kaggle.com/competitions/bengaliai-speech) (16 kHz mono speech).
- **Pretraining Split (`50h_v3_6`):**
  - **31,443 clips** (~50 hours of unique audio), filtered to `min_duration = 3.5s`, `max_duration = 12.0s`.
  - **Crop length:** Random `4.0s` (`64,000` samples → exact `200` frames at `50 Hz`).
  - **Zero repeat-padding:** Short clips (`3.5–4.0s`) are zero-padded and masked out of the JEPA loss via `valid_mask` (never tiled/repeated).
  - **Perceived audio at 15,000 steps (`bs=64`):** `64 × 4.0s × 15,000 = 1,066.7` hours (~21.3 epochs over the 50h subset).
- **Held-Out Evaluation Split (`seed=42`):**
  - Strictly disjoint from pretraining (`3,000` probe-train clips, `400` probe-dev clips, `1.0–8.0s`).

---

## 2. Model Architecture (28.3M Parameters)

| Component | Configuration |
| :--- | :--- |
| **Acoustic Frontend** | 80-bin Log-Mel (`sr=16 kHz`, `n_fft=512`, `win=400` / 25 ms, `hop=80` / 5 ms → 200 Hz, `log(mel + 1e-5)`) + per-utterance CMVN (per-bin mean, utterance-global scalar std) |
| **Subsampler** | 2× strided Conv1d (`80 → 256 → 512`, `kernel=5`, `stride=2`, `GroupNorm(4)`, `GELU`) → exact `50 Hz` (`total_stride = 320` samples/frame) |
| **Input Projection** | `Conv1d(512, 384, kernel_size=1)` + learnable `[MASK]` token (`1 × 1 × 384`, `N(0, 0.02²)`) |
| **Encoder** | 8-layer Pre-Norm Macaron Conformer: `d_model=384`, `num_heads=6`, `ff_dim=1536` (`SiLU`), `RoPE`, `cnn_module_kernel=31`, `conv_norm=LayerNorm`, `dropout=0.0` |
| **Projector** | Token-wise linear layer (`nn.Linear(384, 128)`, no hidden layers, no BN) |
| **Predictor / EMA** | None (single shared encoder, `stop_grad` on clean global target `p_g`) |

---

## 3. Training Hyperparameters & Objective

| Hyperparameter | Run A (Paper-Weighted) | Run B (Balanced / Non-Collapsing) |
| :--- | :---: | :---: |
| **Hardware** | GCP TPU `v5litepod-1` (BF16 AMP, FP32 loss) | GCP TPU `v5litepod-1` (BF16 AMP, FP32 loss) |
| **Batch Size** | `64` (`256s` audio/step; `12,800` frames/step) | `64` (`256s` audio/step; `12,800` frames/step) |
| **Optimizer** | `AdamW(lr=1e-4, betas=(0.9, 0.98), wd=1e-3)` | `AdamW(lr=1e-4, betas=(0.9, 0.98), wd=1e-3)` |
| **LR Schedule** | 2,000-step linear warmup → cosine decay to `5e-6` | 2,000-step linear warmup → cosine decay to `5e-6` |
| **Grad Clip** | `4.0` (global L2 norm) | `4.0` (global L2 norm) |
| **Steps** | Early-stopped at 3,550 (collapsed by 2,750) | **15,000** (completed) |
| **Masking** | 50% ratio, 10-frame (200 ms) contiguous spans, `min_gap=0` | 50% ratio, 10-frame (200 ms) contiguous spans, `min_gap=0` |
| **JEPA Loss** | Masked MSE, **sum over `D=128`**, `stop_grad(p_g)` | Masked MSE, **mean over `D=128`**, `stop_grad(p_g)` |
| **SIGReg** | Fig. 3b Shuffled Marginal (`group_size=64`, `M=256`, `t_max=3.0`, `n_points=17`, global views only) | Fig. 3b Shuffled Marginal (`group_size=64`, `M=256`, `t_max=3.0`, `n_points=17`, global views only) |
| **Loss Weights** | `0.99 * l_jepa + 0.01 * l_sig` | `0.90 * l_jepa + 0.10 * l_sig` |

---

## 4. Downstream ASR Evaluation Protocol

To measure linear phonetic separability cleanly without confounding downstream capacity:
- **Frozen features:** Extract layer 4 (`L4`) and layer 8 (`L8`) Conformer outputs (`384-D` at `50 Hz`) on all `3,400` unseen `seed=42` clips (`3,000` train / `400` dev).
- **Linear CTC probe:** `nn.Sequential(nn.LayerNorm(384), nn.Linear(384, |V|))` trained with `CTCLoss(blank=0)` using `AdamW(lr=3e-3, wd=1e-4)`, batch size `32`, `3,000` steps with cosine decay to `1.5e-4`.
- **Decoding:** Greedy CTC decode, evaluated via `jiwer` CER / WER and non-empty prediction rate on the `400` dev clips.

---

## 5. Results & Observed Failure Modes

All models below were trained on the **exact same 50h Bengali subset** and evaluated with the **exact same `seed=42` Linear CTC probe**:

| Model / Run | Steps | Objective / Regularizer | `L4 LinCER` | `L8 LinCER` | Non-empty | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Raw `mel_80` | — | 80-bin Log-Mel control | `0.9885` | `0.9885` | `0.15` | Raw acoustic baseline |
| GLaS-JEPA (Unshuffled SIGReg, `bs=160`) | 17k | `0.99 * sum_D + 0.01 * SIGReg(N=32k)` | `0.9639` | `0.9738` | — | Over-regularized (`l_sig=113.6`) |
| **GLaS-JEPA Run A (Paper-Weighted)** | 3.55k | `0.99 * sum_D + 0.01 * Shuffled SIGReg(64)` | *(collapsed)* | *(collapsed)* | — | Rank-1 collapse by step 2,750 (`eff_rank=1.001`) |
| GLaS-JEPA (GPU 3.5k, `bs=80`) | 3.5k | `0.99 * sum_D + 0.01 * SIGReg` | `0.8576` | — | `0.99` | Pre-collapse checkpoint |
| **GLaS-JEPA Run B (Balanced, Non-Collapsing)** | **15k** | **`0.90 * mean_D + 0.10 * Shuffled SIGReg(64)`** | **`0.8472`** | **`0.9035`** | **`1.00`** | **Healthy (`eff_rank=76.5`, `l_sig=1.11`, `l_jepa=0.353`)** |
| Original wav2vec 2.0 (HF `Wav2Vec2ForPreTraining`) | 15k | Discrete Gumbel VQ (`2×320`) + InfoNCE | `0.8124` | `0.8350` | `1.00` | Control baseline |
| Continuous `h0` Frame InfoNCE + VISReg (same 8L Conformer) | 17k | Continuous in-utterance InfoNCE + VISReg (no VQ) | **`0.6809`** | **`0.7056`** | **`1.00`** | Same backbone, **−16.6 CER** vs GLaS-JEPA |

### Key Diagnostic Observations

1. **Why Run A (`0.99 * sum_D + 0.01 * Shuffled SIGReg`) collapsed to rank 1:**
   - With `EppsPulley(t_max=3.0)` and `group_size=64`, a collapsed constant vector yields `l_sig ≈ 30.7`, while an isotropic Gaussian `N(0, I)` yields `l_sig ≈ 1.0`.
   - When `l_jepa` sums over `D=128`, non-collapsed `l_jepa` is `~30–60`. Thus under `0.99 * l_jepa + 0.01 * l_sig`:
     - Collapsed loss: `0.99 × 0 + 0.01 × 30.7 = 0.31`
     - Non-collapsed isotropic loss: `0.99 × 32 + 0.01 × 1.0 = 31.7` (100× higher!)
   - Consequently, by step 2,750 `l_jepa` dropped to `0.0003`, `effective_rank` collapsed from `31.9 → 1.001`, and `l_sig` stayed at `26–31`.
2. **Why Run B (`0.90 * mean_D + 0.10 * Shuffled SIGReg`) did NOT collapse, yet still underperformed on ASR:**
   - Rescaling to `mean_D` + `0.10` SIGReg made collapsed loss (`3.07`) strictly higher than even uncorrelated isotropic noise (`1.90`).
   - Optimization was completely healthy across all 15,000 steps: `effective_rank` rose steadily `29.3 → 76.54`, `l_sig` converged smoothly `28.45 → 1.108`, and `l_jepa` converged to `0.353`.
   - However, downstream linear ASR CER barely improved over 3.5k steps (`0.8576 → 0.8472` on `L4`, regressing to `0.9035` on `L8`), and our live online CTC probe actually peaked early around step 1,500 (`0.768`) before drifting upward (`0.93`) as `lag3_corr` fell `0.35 → 0.12`.

---

## 6. Questions for the Authors

We would love to check whether any detail in our reproduction diverges from the paper's actual training code:

1. **Loss & Epps-Pulley scaling:** In your implementation, is the JEPA MSE summed or averaged over `D`, and is `EppsPulley` multiplied by `group_size` (batch size `B`) or normalized by `group_size`? What effective `group_size` / batch size did you use for Shuffled Marginal SIGReg?
2. **Projector & normalization:** Does your projector use `BatchNorm1d` or `LayerNorm`, or is it a single linear layer? Does SIGReg apply to **global views only** or **both global and local views**?
3. **Architecture details:** Does the Conformer use `dropout > 0` (e.g., `0.1`) or `BatchNorm1d` in the conv module, or a separate lightweight predictor head on top of the encoder?
4. **Data scale / masking:** Does GLaS-JEPA require a specific masking schedule (e.g., multiple masked local views per global view, or a different span length / mask ratio) or a larger dataset/batch size before linear phonetic separability emerges?
