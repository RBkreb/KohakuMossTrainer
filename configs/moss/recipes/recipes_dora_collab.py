"""DoRA + the magnitude-direction collaborative loss (arXiv:3820915) at the paper's
hyperparameters, with the 24 GB bf16 VRAM and precision layers. `weight = 0` in
`DORA_COLLAB` reports `collab/rho` without touching the loss -- run that first: in this
repo's own measurement DoRA starts at rho = +0.001 on MOSS-Image, not the paper's -0.31.
Drives scripts/train/moss.py.

    kogine run scripts/train/moss.py --config configs/moss/recipes/recipes_dora_collab.py
"""

from kohakuengine import use_config

use_config("../_base/base_lora.py")
use_config("../algo/algo_dora_collab.py")
use_config("../vram/vram_24g.py")
use_config("../precision/precision_bf16.py")

RUN_NAME = "dora-collab-r16"
