"""Algorithm layer for scripts/train/moss.py: DoRA with the magnitude-direction
collaborative loss (arXiv:3820915) at the paper's hyperparameters. Composed after
configs/moss/_base/base_lora.py; see docs/internals/adapter-collab.md."""

ALGO = "lora"
DIM = 16
ALPHA = 16.0
DORA = True
DORA_DETACH = True
DORA_COLLAB = {
    "weight": 0.01,
    "target": -0.55,
    "kappa": 0.1,
    "lmin": 0.5,
    "lmax": 2.0,
}
