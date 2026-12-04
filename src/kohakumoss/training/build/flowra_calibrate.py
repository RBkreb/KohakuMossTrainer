"""FLowRA calibration run: one forward + backward per calibration batch on the frozen
base, the per-block flow descriptor and output-gradient norms, the greedy rank
allocation, and <run>/flowra_ranks.json. Runs between the base model and the adapter
build (build_model's `profile` callback). See docs/internals/adapter-flowra.md."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from lycoris.wrapper import LycorisNetwork
from torch import Tensor, nn

from kohakumoss.adapters import flowra
from kohakumoss.adapters.build.config import config_from_knobs
from kohakumoss.adapters.build.presets import resolve_preset
from kohakumoss.diffusion.objective import WEIGHTINGS
from kohakumoss.diffusion.timestep import TIMESTEPS
from kohakumoss.logging.log import get_logger, hl, timed
from kohakumoss.parallel.launch import rank0_value
from kohakumoss.precision import autocast_factory
from kohakumoss.training.build.loop import build_batcher, fixed_batches, resumed_from
from kohakumoss.training.build.objective import build_loss, is_masked
from kohakumoss.training.step import TrainStep
from kohakumoss_common.registry import build

log = get_logger(__name__)

TARGET = re.compile(r"layers\.(\d+)\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)$")
ATTN = frozenset(("q", "k", "v", "o"))
GATE = "flowra-ranks"
# module kwargs the enumeration must not honour (they read the base weight)
DEFERRED = ("weight_decompose", "wd_on_out", "rescaled", "use_data_init")


@dataclass(frozen=True)
class _Target:
    """One calibration target: its module path, block, sub-layer and weight shape."""

    path: str
    block: int
    sub: str
    module: nn.Module
    shape: tuple[int, int]


@dataclass
class _Capture:
    """The calibration's running statistics. Each descriptor is folded at the next
    block's tap (block states stay on the device; only per-target scalar sums
    accumulate), and the checkpointed forward's recompute pass is skipped: the first
    fire already holds the same values."""

    targets: list[_Target]
    d_acc: dict[str, Tensor] = field(default_factory=dict)
    g_acc: dict[str, Tensor] = field(default_factory=dict)
    d_n: dict[str, int] = field(default_factory=dict)
    g_n: dict[str, int] = field(default_factory=dict)
    by_center: dict[tuple[str, int], list[str]] = field(default_factory=dict)
    seg: Tensor | None = None
    seg_long: Tensor | None = None
    batch: int = 0
    tapped: set = field(default_factory=set)
    in_l: Tensor | None = None
    mid_l: Tensor | None = None
    first_in: Tensor | None = None
    prev_out: Tensor | None = None
    pending: tuple | None = None

    def __post_init__(self):
        for t in self.targets:
            self.d_n[t.path] = 0
            self.g_n[t.path] = 0
            self.by_center.setdefault((t.sub, t.block), []).append(t.path)

    def begin(self, batch: int, seg: Tensor) -> None:
        """Per-batch reset: the packed sample index of every token."""
        self.batch = batch
        self.seg = seg
        self.seg_long = seg.long()
        self.tapped.clear()
        self.in_l = self.mid_l = self.first_in = self.prev_out = None
        self.pending = None

    def _add(self, sub: str, block: int, d: Tensor) -> None:
        paths = self.by_center.get((sub, block))
        if not paths:
            return
        total = d.sum().detach()
        for path in paths:
            self.d_acc[path] = self.d_acc.get(path, total.new_zeros(())) + total
            self.d_n[path] += self.batch

    def taps(self, index: int):
        """(attention, FFN) write taps of block `index`. The attention tap folds the
        previous block's FFN descriptor (its `mid` neighbour arrives here); the FFN tap
        folds this block's attention descriptor and parks the block for the next tap."""

        def attn(out: Tensor, x: Tensor, r: float) -> None:
            if index in self.tapped:
                return
            with torch.no_grad():
                mid = out.detach()
                if self.pending is not None:
                    block, pm, po = self.pending
                    self.pending, self.prev_out = None, po
                    self._add(
                        "ffn",
                        block,
                        flowra.flow_magnitude(pm, po, mid, self.seg, self.batch),
                    )
                self.in_l, self.mid_l = x.detach(), mid
                if self.first_in is None:
                    self.first_in = self.in_l

        def ffn(out: Tensor, x: Tensor, r: float) -> None:
            if index in self.tapped:
                return
            with torch.no_grad():
                self.tapped.add(index)
                outd = out.detach()
                self._add(
                    "attn",
                    index,
                    flowra.flow_magnitude(
                        self.in_l, self.mid_l, outd, self.seg, self.batch
                    ),
                )
                self.pending = (index, self.mid_l, outd)

        return attn, ffn

    def grad_hook(self, path: str):
        """Accumulate per-sample ||grad of the loss w.r.t. the module output||."""

        def hook(grad: Tensor) -> None:
            flat = grad.detach().float().reshape(grad.shape[0], -1)
            per_token = flat.pow(2).sum(-1)
            sums = flat.new_zeros(self.batch)
            sums.index_add_(0, self.seg_long, per_token)
            self.g_acc[path] = (
                self.g_acc.get(path, sums.new_zeros(())) + sums.sqrt().sum()
            )
            self.g_n[path] += self.batch

        return hook

    def finish(self) -> None:
        """Fold the last block's FFN descriptor with the shifted window
        `(out_{N-2}, mid_{N-1}, out_{N-1})` (`in_0` for a single executed block)."""
        if self.pending is None:
            return
        block, pm, po = self.pending
        self.pending = None
        prev = self.prev_out if self.prev_out is not None else self.first_in
        if prev is not None:
            with torch.no_grad():
                self._add(
                    "ffn",
                    block,
                    flowra.flow_magnitude(prev, pm, po, self.seg, self.batch),
                )

    def d_mean(self, path: str) -> float:
        """The target's mean |D| over the calibration samples (0 for a block the
        forward never visited)."""
        total = self.d_acc.get(path)
        return 0.0 if total is None else float(total) / max(self.d_n[path], 1)

    def g_mean(self, path: str) -> float:
        """The target's mean per-sample output-gradient norm (0 without a gradient)."""
        total = self.g_acc.get(path)
        return 0.0 if total is None else float(total) / max(self.g_n[path], 1)


def calibrator_for(k: dict, loader, output_dir, device, prec, rank: int, world: int):
    """Build_model's `profile` callback of a FLowRA run; None when the knob is off or
    the run's ranks file is reused (its allocation knobs match, or the run resumes) —
    either way `FLOWRA_RANKS` is set from it."""
    if not flowra.enabled(k):
        return None
    if resumed_from(k, output_dir) is not None:
        ranks = flowra.load_ranks(output_dir)
        if ranks is None:
            raise SystemExit(
                f"FLOWRA: resume without {flowra.RANKS_FILE} in {output_dir}"
            )
        k["FLOWRA_RANKS"] = ranks
        log.info(f"FLOWRA: {hl(len(ranks))} allocated ranks from the run directory")
        return None
    body = flowra.load_body(output_dir)
    if body is not None and body.get("report", {}).get("spec") == flowra.flow_spec(k):
        ranks = {str(p): int(r) for p, r in body["ranks"].items()}
        k["FLOWRA_RANKS"] = ranks
        kept = sum(1 for r in ranks.values() if r > 0)
        log.info(
            f"FLOWRA: reusing {hl(kept)} allocated ranks in {output_dir} "
            f"(its allocation knobs match; delete {flowra.RANKS_FILE} to recalibrate)"
        )
        return None
    autocast = autocast_factory(prec, device)

    def profile(backbone, built) -> None:
        def choose() -> str:
            ranks = _calibrate(k, backbone, built, loader, output_dir, device, autocast)
            return json.dumps(ranks)

        payload = rank0_value(GATE, choose, rank, world)
        k["FLOWRA_RANKS"] = {str(p): int(r) for p, r in json.loads(payload).items()}

    return profile


def _calibrate(
    k: dict, backbone, built, loader, output_dir, device, autocast
) -> dict[str, int]:
    """Profile, allocate, write the ranks file; returns the per-path ranks."""
    spec = flowra.spec_of(k)
    targets = _enumerate(backbone, config_from_knobs(k))
    capture = _Capture(targets)
    step = _noise_step(k, built, device, autocast)
    batches = fixed_batches(
        loader, build_batcher(k, built, device), int(spec["batches"])
    )
    if not batches:
        raise SystemExit("FLOWRA: the data loader produced no calibration batch")
    with timed(
        log, f"FLOWRA calibration ({len(targets)} layers, {len(batches)} batches)"
    ):
        used = _profile(backbone, capture, step, batches, autocast)
    norms = {t.path: _weight_norm(t.module) for t in targets}
    criticality = {}
    for t in targets:
        criticality[t.path] = (
            abs(capture.d_mean(t.path)) * capture.g_mean(t.path) * norms[t.path]
        )
    base = sum(p.numel() for p in backbone.parameters())
    budget = flowra.budget_params(spec, base)
    ranks, spent = flowra.allocate(
        criticality,
        {t.path: t.shape for t in targets},
        budget,
        float(spec["gamma"]),
        spec["max_rank"],
    )
    kept = {p: r for p, r in ranks.items() if r > 0}
    if not kept:
        raise SystemExit(
            f"FLOWRA: the budget ({budget} parameters) buys no rank on any target; "
            f"raise FLOWRA['budget'] (one rank costs m + n of its module)"
        )
    report = {
        "spec": flowra.flow_spec(k),
        "batches": used,
        "layers": len(targets),
        "adapted": len(kept),
        "budget_params": budget,
        "used_params": sum(spent.values()),
        "criticality": criticality,
        "descriptor": {t.path: capture.d_mean(t.path) for t in targets},
        "grad_norm": {t.path: capture.g_mean(t.path) for t in targets},
        "ranks": ranks,
    }
    path = flowra.save_ranks(output_dir, ranks, report)
    ranks_only = list(kept.values())
    log.info(
        f"FLOWRA: {hl(len(kept))}/{len(targets)} layers adapted, "
        f"{hl(sum(spent.values()))}/{hl(budget)} params, ranks "
        f"{min(ranks_only)}..{max(ranks_only)}; {path}"
    )
    return ranks


def _enumerate(backbone, config) -> list[_Target]:
    """The preset's joint-block targets, built as rank-1 modules to read their paths."""
    preset, _ = resolve_preset(config.preset, config.prefix)
    kwargs = {
        name: value
        for name, value in config.module_kwargs().items()
        if name not in DEFERRED
    }
    LycorisNetwork.apply_preset(preset)
    net = LycorisNetwork(
        backbone,
        multiplier=1.0,
        lora_dim=1,
        alpha=1,
        dropout=0.0,
        rank_dropout=0.0,
        module_dropout=0.0,
        network_module=config.lycoris_algo,
        warn_on_unmatched=False,
        **kwargs,
    )
    names = {id(m): n for n, m in backbone.named_modules()}
    targets = []
    try:
        for lyco in net.loras:
            module = lyco.org_module[0]
            path = names[id(module)]
            found = TARGET.match(path)
            if found is None:
                raise SystemExit(
                    f"FLOWRA calibrates joint-block targets (layers.N.proj.*) only; "
                    f"PRESET matched {path!r}: drop the text / modulation / head "
                    f"targets from the preset"
                )
            sub = "attn" if found.group(2) in ATTN else "ffn"
            targets.append(
                _Target(
                    path,
                    int(found.group(1)),
                    sub,
                    module,
                    (module.out_features, module.in_features),
                )
            )
    finally:
        net.loras = []
    if not targets:
        raise SystemExit("FLOWRA: the preset matched no joint-block target")
    return targets


def _noise_step(k: dict, built, device, autocast) -> TrainStep:
    """The training step's noising / loss, without adapters or an optimiser."""
    return TrainStep(
        backbone=built.backbone,
        loss_fn=build_loss(k, built),
        weighting=build(k.get("WEIGHTING") or "none", WEIGHTINGS),
        sampler=build({"name": k["TIMESTEP"], **k["TIMESTEP_KWARGS"]}, TIMESTEPS),
        normalizer=_passthrough,
        autocast=autocast,
        device=device,
        seed=k["SEED"],
        masked=is_masked(k),
    )


def _passthrough(loss_sum: Tensor, denom: Tensor) -> Tensor:
    """The profiling step's denominator-free normalizer (never divides)."""
    return loss_sum


def _attach(backbone, capture: _Capture) -> Callable[[], None]:
    """Block taps and target output hooks; returns the detach callable."""
    saved = []
    for i, block in enumerate(backbone.layers):
        saved.append((block, block._tap_attn, block._tap_ffn))
        block.bind_write_taps(*capture.taps(i))
    handles = [
        t.module.register_forward_hook(_output_hook(capture, t.path))
        for t in capture.targets
    ]

    def detach() -> None:
        for handle in handles:
            handle.remove()
        for block, attn, ffn in saved:
            block.bind_write_taps(attn, ffn)

    return detach


def _output_hook(capture: _Capture, path: str):
    """Track the target module's output through the frozen graph (a leaf when the
    forward runs without grad, as the base's parameters are frozen here)."""

    def hook(module, args, output):
        if not torch.is_grad_enabled() or not isinstance(output, Tensor):
            return None
        src = output if output.requires_grad else output.detach().requires_grad_(True)
        src.register_hook(capture.grad_hook(path))
        return src.clone()

    return hook


def _profile(backbone, capture: _Capture, step: TrainStep, batches, autocast) -> int:
    """The forward + backward calibration passes; returns the batches used."""
    flags = {id(p): p.requires_grad for p in backbone.parameters()}
    backbone.requires_grad_(False)
    detach = _attach(backbone, capture)
    used = 0
    try:
        for i, batch in enumerate(batches):
            p = step.noise(batch, i)
            capture.begin(p.seq.batch, p.seq.seg_joint)
            with torch.enable_grad():
                with autocast():
                    pred = backbone(p.z, p.text, p.sigma, p.seq)
                loss = step.loss_fn(pred, p.target, p.seq.seg_img, p.weight, p.mask)
            loss.backward()
            capture.finish()
            used += 1
            del pred, loss
    finally:
        detach()
        for param in backbone.parameters():
            param.requires_grad_(flags.get(id(param), True))
        backbone.zero_grad(set_to_none=True)
    return used


def _weight_norm(module) -> float:
    """||W||_F of a target's base weight, fp32."""
    with torch.no_grad():
        weight = module.base_weight(torch.float32)
        return float(weight.norm()) if weight.numel() else 1.0
