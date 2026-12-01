"""DoRA magnitude-direction collaborative reinforcement (arXiv:3820915): a penalty that
steers each block's magnitude/direction update correlation toward a target measured on
full fine-tuning.

For an adapted layer with magnitude `m` and low-rank update `dV = BA`, the paper's score
is `rho = Corr(dm, dV)` with `dm = m - m(init)`, a block's score aggregates its
projections, and `weight * gain * (rho - target)^2` is added to the task loss with a
gain that grows with the deviation. Neither `BA` nor a merged weight is formed here: the
norm of `BA` over the magnitude's own axis is the diagonal of `B (A A^T) B^T` (resp.
`A^T (B^T B) A`), so a layer costs O(out r^2) and per step the whole adapter a few
milliseconds.

Four points the paper leaves open, decided here (docs/internals/adapter-collab.md):
`dV` is `BA` rather than `V(t) - V(0)` (the latter reads every base weight, every step);
a block concatenates its projections instead of averaging their correlations; the block
losses are averaged rather than summed (the paper sums over 12 LLM layers, this model
has 42 blocks); and the gain is `detach`ed -- it is a controller constant, not a trained
scalar.

`weight = 0` keeps every diagnostic and adds nothing to the loss. That is the measurement
worth running first: it says whether DoRA's correlation on this model sits anywhere near
the target the paper assumes it is far from.
"""

import re
from dataclasses import dataclass

import torch
from torch import Tensor

DEFAULTS = {"weight": 0.01, "target": -0.55, "kappa": 0.1, "lmin": 0.5, "lmax": 2.0}
KEYS = frozenset(DEFAULTS)
EPS = 1e-12
BLOCK = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def block_of(path: str) -> int:
    """The joint-block index of a module path; raises when the path has none."""
    found = BLOCK.search(path)
    if found is None:
        raise ValueError(
            f"DORA_COLLAB needs block-structured module paths (layers.N), got {path!r}"
        )
    return int(found.group(1))


def corr(x: Tensor, y: Tensor) -> Tensor:
    """Pearson correlation of two 1-D vectors; 0 when either has no spread."""
    xc = x - x.mean()
    yc = y - y.mean()
    return (xc @ yc) / (xc.norm() * yc.norm()).clamp_min(EPS)


def axis_norms(up: Tensor, down: Tensor, on_out: bool) -> Tensor:
    """`||(up @ down)_i||` per output row (`on_out`) or per input column, fp32, from the
    Gram form `diag(B (A A^T) B^T)` resp. `diag(A^T (B^T B) A)`."""
    b, a = up.float(), down.float()
    if on_out:
        return ((b @ (a @ a.t())) * b).sum(-1).clamp_min(0).sqrt()
    at = a.t()
    return ((at @ (b.t() @ b)) * at).sum(-1).clamp_min(0).sqrt()


@dataclass(frozen=True)
class _Entry:
    """One adapted layer's contribution: its magnitude and low-rank factors."""

    path: str
    block: int
    mag: Tensor
    up: Tensor
    down: Tensor
    on_out: bool


class CollabTerm:
    """The block-level collaborative loss of `DORA_COLLAB` over an adapter set.

    `take()` returns (the loss, or None when `weight` is 0 or no block is active, the
    detached metrics). The magnitude's build-time value is snapshotted in the
    constructor, which runs before any resume load: the DoRA init is the base weight's
    own norm, so `dm` is measured from the same origin on a fresh run and on a resume.
    """

    def __init__(self, entries: list[_Entry], spec: dict):
        self.entries = entries
        self.weight = float(spec["weight"])
        self.target = float(spec["target"])
        self.kappa = float(spec["kappa"])
        self.lmin = float(spec["lmin"])
        self.lmax = float(spec["lmax"])
        self.m0 = [e.mag.detach().clone() for e in entries]
        grouped: dict[int, list[int]] = {}
        for i, e in enumerate(entries):
            grouped.setdefault(e.block, []).append(i)
        self.blocks = [(block, tuple(ix)) for block, ix in sorted(grouped.items())]

    def take(self) -> tuple[Tensor | None, dict]:
        """(loss, metrics): one Pearson per block over its concatenated `dm` / `||dV||`,
        the loss the mean of `weight * gain * (rho - target)^2` over the active blocks.

        A block is active when both sides have spread; at step 0 the magnitude has not
        moved and the update is zero, so `rho` is undefined there and the block is
        skipped rather than turned into a NaN.
        """
        if not self.entries:
            return None, {}
        device = self.entries[0].mag.device
        terms, rhos, gains = [], [], []
        for _, idx in self.blocks:
            dm = torch.cat([self.entries[i].mag - self.m0[i] for i in idx])
            dn = torch.cat(
                [
                    axis_norms(
                        self.entries[i].up, self.entries[i].down, self.entries[i].on_out
                    )
                    for i in idx
                ]
            )
            if not bool(((dm.std() > EPS) & (dn.std() > EPS)).item()):
                continue
            rho = corr(dm, dn)
            err = rho - self.target
            gain = (1.0 + err.detach().abs() / self.kappa).clamp(self.lmin, self.lmax)
            terms.append(self.weight * gain * err.pow(2))
            rhos.append(rho.detach())
            gains.append(gain)
        active = len(terms)
        metrics = {"collab_active": torch.tensor(float(active), device=device)}
        if not active:
            return None, metrics
        rho = torch.stack(rhos)
        gain = torch.stack(gains)
        metrics.update(
            {
                "collab_rho": rho.mean(),
                "collab_rho_std": rho.std(unbiased=False),
                "collab_rho_min": rho.min(),
                "collab_rho_max": rho.max(),
                "collab_error": (rho - self.target).abs().mean(),
                "collab_gain": gain.mean(),
            }
        )
        if self.weight <= 0:
            return None, metrics
        loss = sum(terms) / active
        metrics["collab_loss"] = loss.detach()
        metrics["collab_lambda"] = gain.mean() * self.weight
        return loss, metrics


def _entry(target) -> _Entry:
    """One target's entry; the magnitude's length picks the axis (a DoRA scale is per
    output channel with the default `wd_on_out`, per input channel otherwise)."""
    lyco = target.lyco
    up = getattr(getattr(lyco, "lora_up", None), "weight", None)
    down = getattr(getattr(lyco, "lora_down", None), "weight", None)
    mag = getattr(lyco, "dora_scale", None)
    if up is None or down is None or mag is None:
        lack = "dora_scale" if mag is None else "lora_up / lora_down"
        raise ValueError(
            f"DORA_COLLAB needs DoRA low-rank factors on every target; "
            f"{target.path} has no {lack}"
        )
    mag = mag.float().reshape(-1)
    on_out = mag.numel() == up.shape[0]
    if not on_out and mag.numel() != down.shape[1]:
        raise ValueError(
            f"DORA_COLLAB: {target.path}'s magnitude has {mag.numel()} entries, neither "
            f"the output ({up.shape[0]}) nor the input ({down.shape[1]}) dimension"
        )
    return _Entry(target.path, block_of(target.path), mag, up, down, on_out)


def build_collab(k: dict, aset):
    """The `DORA_COLLAB` term over an adapter set; None without the knob or targets.

    `{}` means "on with the defaults" (the EVA convention); `None` / `False` is off.
    """
    spec = k.get("DORA_COLLAB")
    if spec is None or spec is False:
        return None
    targets = list(getattr(aset, "targets", ()))
    if not targets:
        return None
    return CollabTerm([_entry(t) for t in targets], {**DEFAULTS, **spec})


def collab_problems(k: dict) -> list[str]:
    """DORA_COLLAB: known keys with the right types and ranges, on a DoRA adapter."""
    spec = k.get("DORA_COLLAB")
    if spec is None or spec is False:
        return []
    if not isinstance(spec, dict):
        return [f"DORA_COLLAB must be a dict, got {spec!r}"]
    unknown = sorted(set(spec) - KEYS)
    if unknown:
        return [f"DORA_COLLAB: unknown keys {unknown}, allowed {sorted(KEYS)}"]
    cfg = {**DEFAULTS, **spec}
    p = []

    def number(name: str, low: float, strict: bool) -> None:
        value = cfg[name]
        bad = isinstance(value, bool) or not isinstance(value, (int, float))
        if bad or (value <= low if strict else value < low):
            op = ">" if strict else ">="
            p.append(
                f"DORA_COLLAB[{name!r}] must be a number {op} {low}, got {value!r}"
            )

    number("weight", 0, strict=False)
    number("kappa", 0, strict=True)
    number("lmin", 0, strict=False)
    number("lmax", 0, strict=False)
    target = cfg["target"]
    if (
        isinstance(target, bool)
        or not isinstance(target, (int, float))
        or not -1.0 < float(target) < 1.0
    ):
        p.append(f"DORA_COLLAB['target'] must be a number in (-1, 1), got {target!r}")
    if cfg["lmax"] < cfg["lmin"]:
        p.append(
            f"DORA_COLLAB['lmax'] must be >= 'lmin', got {cfg['lmin']} > {cfg['lmax']}"
        )
    if not k.get("DORA"):
        p.append(
            "DORA_COLLAB needs DORA=True: it reads the magnitude and the low-rank update"
        )
    if k.get("ALGO") == "full":
        p.append("DORA_COLLAB is adapter-only (ALGO != 'full')")
    if k.get("NARA"):
        p.append("DORA_COLLAB does not apply to NaRA (its delta is sigma-conditioned)")
    return p
