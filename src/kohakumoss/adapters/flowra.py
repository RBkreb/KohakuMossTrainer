"""FLowRA (MDPI MAKE 2026) rank allocation: the budget allocator, the calibration
flow descriptor, the per-module ranks file and the knob problems. Static module-level
allocation only (no runtime rank refinement, no block-level ranks). See
docs/internals/adapter-flowra.md."""

import heapq
import json
import math
from pathlib import Path

from torch import Tensor

DEFAULTS = {"budget": 0.0087, "batches": 32, "gamma": 1.0, "max_rank": None}
KEYS = frozenset(DEFAULTS)
RANKS_FILE = "flowra_ranks.json"
EPS = 1e-8
ALGOS = ("lora", "locon")


def enabled(k: dict) -> bool:
    """FLOWRA knob on (None / False off; a dict, `{}` for the defaults, on)."""
    spec = k.get("FLOWRA")
    return spec is not None and spec is not False


def spec_of(k: dict) -> dict:
    """The FLOWRA settings over the defaults."""
    return {**DEFAULTS, **(k.get("FLOWRA") or {})}


def budget_params(spec: dict, base_params: int) -> int:
    """The adapter budget in parameters: a fraction of `base_params` below 1, else an
    absolute count."""
    budget = float(spec["budget"])
    return int(round(budget * base_params)) if budget < 1 else int(budget)


def problems(k: dict) -> list[str]:
    """FLOWRA knob problems: the adapter algorithm, the budget form, the calibration
    batch count, INIT_FROM."""
    spec = k.get("FLOWRA")
    if spec is None or spec is False:
        return []
    if not isinstance(spec, dict):
        return [f"FLOWRA must be a dict ({{}} = defaults) or False, got {spec!r}"]
    p = []
    unknown = sorted(set(spec) - KEYS)
    if unknown:
        p.append(f"FLOWRA: unknown keys {unknown}, allowed {sorted(KEYS)}")
    cfg = {**DEFAULTS, **spec}
    budget = cfg["budget"]
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        bad_budget = True
    elif isinstance(budget, int):
        bad_budget = budget < 1
    else:
        bad_budget = not 0 < budget < 1
    if bad_budget:
        p.append(
            f"FLOWRA['budget'] must be a fraction of the base model's parameters in "
            f"(0, 1) or an absolute parameter count >= 1, got {budget!r}"
        )
    batches = cfg["batches"]
    if isinstance(batches, bool) or not isinstance(batches, int) or batches < 1:
        p.append(f"FLOWRA['batches'] must be an int >= 1, got {batches!r}")
    gamma = cfg["gamma"]
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not gamma > 0:
        p.append(f"FLOWRA['gamma'] must be a number > 0, got {gamma!r}")
    max_rank = cfg["max_rank"]
    if max_rank is not None and (
        isinstance(max_rank, bool) or not isinstance(max_rank, int) or max_rank < 1
    ):
        p.append(f"FLOWRA['max_rank'] must be None or an int >= 1, got {max_rank!r}")
    algo = k.get("ALGO", "lora")
    if algo not in ALGOS:
        p.append(
            f"FLOWRA allocates per-module LoRA ranks; ALGO must be one of {ALGOS}, "
            f"got {algo!r}"
        )
    if k.get("INIT_FROM"):
        p.append(
            "FLOWRA cannot combine with INIT_FROM: the allocated ranks set the "
            "adapter shapes a run trains, an init checkpoint fixes its own"
        )
    return p


def _seg_sum(values: Tensor, seg: Tensor, batch: int) -> Tensor:
    """Sum per-token `values` [T] into their samples [batch] (`seg` [T] holds the
    sample index of each token)."""
    return values.new_zeros(batch).index_add_(0, seg.long(), values)


def flow_magnitude(
    prev: Tensor, cur: Tensor, nxt: Tensor, seg: Tensor, batch: int
) -> Tensor:
    """|D| per sample of the three-point flow descriptor (acceleration x velocity x
    directional alignment) over the packed token axis."""
    p, c, n = prev.float(), cur.float(), nxt.float()
    acc = n - 2.0 * c + p
    vel = c - p
    center = _seg_sum((c * c).sum(-1), seg, batch).sqrt()
    acc_n = _seg_sum((acc * acc).sum(-1), seg, batch).sqrt()
    vel_n = _seg_sum((vel * vel).sum(-1), seg, batch).sqrt()
    align = _seg_sum((acc * vel).sum(-1), seg, batch)
    d = acc_n / (center + EPS) * vel_n / (center + EPS) * align / (acc_n * vel_n + EPS)
    return d.abs()


def allocate(
    criticality: dict[str, float],
    shapes: dict[str, tuple[int, int]],
    budget: int,
    gamma: float = 1.0,
    max_rank: int | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Greedy integer ranks under `budget`: proportional to C^gamma over the rank cost
    m + n, then increments by marginal utility C / (used + cost). Caps at min(m, n) and
    `max_rank`. Returns (ranks, spent parameters per name)."""
    names = list(criticality)
    cost = {n: int(shapes[n][0] + shapes[n][1]) for n in names}
    cap = {n: int(min(shapes[n])) for n in names}
    if max_rank is not None:
        for n in names:
            cap[n] = min(cap[n], int(max_rank))
    crit = {n: max(float(criticality[n]), 0.0) for n in names}
    powered = {n: crit[n] ** gamma if crit[n] > 0 else 0.0 for n in names}
    c_total = sum(powered.values())
    ranks = {}
    used = {}
    for n in names:
        r = math.floor(budget * powered[n] / (c_total * cost[n])) if c_total > 0 else 0
        r = max(0, min(r, cap[n]))
        ranks[n] = r
        used[n] = r * cost[n]
    remaining = budget - sum(used.values())
    order = {n: i for i, n in enumerate(names)}
    heap = [
        (-crit[n] / (used[n] + cost[n]), order[n], n)
        for n in names
        if ranks[n] < cap[n]
    ]
    heapq.heapify(heap)
    while heap:
        _, _, n = heapq.heappop(heap)
        if ranks[n] >= cap[n] or cost[n] > remaining:
            continue
        ranks[n] += 1
        remaining -= cost[n]
        used[n] += cost[n]
        if ranks[n] < cap[n] and cost[n] <= remaining:
            heapq.heappush(heap, (-crit[n] / (used[n] + cost[n]), order[n], n))
    return ranks, used


def flow_spec(k: dict) -> dict:
    """The knobs a ranks file's allocation depends on (a change invalidates reuse;
    `batches` is not one: the ranks are the artifact)."""
    spec = spec_of(k)
    return {
        "preset": json.dumps(k.get("PRESET"), sort_keys=True, default=str),
        "variant": k.get("VARIANT"),
        "transformer": k.get("TRANSFORMER"),
        "budget": spec["budget"],
        "gamma": spec["gamma"],
        "max_rank": spec["max_rank"],
    }


def ranks_path(run_dir) -> Path:
    """The run's FLowRA ranks file."""
    return Path(run_dir) / RANKS_FILE


def load_body(run_dir) -> dict | None:
    """The whole ranks file (`ranks` + `report`), or None without it."""
    path = ranks_path(run_dir)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_ranks(run_dir) -> dict[str, int] | None:
    """The allocated ranks of the run (every preset target, 0 = not adapted), or None
    without the file."""
    body = load_body(run_dir)
    if body is None:
        return None
    return {str(name): int(rank) for name, rank in body["ranks"].items()}


def save_ranks(run_dir, ranks: dict[str, int], report: dict) -> str:
    """Write the ranks and the calibration report; returns the path."""
    path = ranks_path(run_dir)
    body = {"ranks": ranks, "report": report}
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return str(path)
