# GLaS-JEPA Minimal Reproduction

Minimal, self-contained PyTorch reproduction of **GLaS-JEPA** (`arXiv:2609.37798`) created to verify implementation fidelity with the authors.

- **[`train_glasjepa.py`](./train_glasjepa.py):** Single-file, dependency-minimal training script (Log-Mel + Conv frontend, 8-layer RoPE Conformer, linear 128-D projector, 50% 10-frame span masking, masked MSE JEPA loss, and Fig. 3b Shuffled Marginal SIGReg).
- **[`SETUP_AND_RESULTS.md`](./SETUP_AND_RESULTS.md):** Full description of the dataset, model architecture, hyperparameters, downstream Linear CTC evaluation protocol, observed rank-1 collapse & non-collapsing plateau results, and specific fidelity questions.

## Quickstart

```bash
pip install -r requirements.txt

# Paper-weighted sum-over-D (collapsed to rank 1 at bs=64)
python train_glasjepa.py --manifest /path/to/train.jsonl --sum-over-dim --jepa-weight 0.99 --sigreg-weight 0.01

# Balanced mean-over-D (non-collapsing, eff_rank ~ 76.5, L4 LinCER = 0.8472)
python train_glasjepa.py --manifest /path/to/train.jsonl --jepa-weight 0.90 --sigreg-weight 0.10
```
