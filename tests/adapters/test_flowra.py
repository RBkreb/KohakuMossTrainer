"""FLowRA core (no model): the greedy allocator's budget / caps, the packed-token
flow descriptor, the budget forms, the knob problems and the ranks file."""

import json

import pytest
import torch

from kohakumoss.adapters import flowra

pytestmark = pytest.mark.cpu


def test_allocate_spends_under_budget_and_respects_caps():
    shapes = {f"m{i}": (64, 64) for i in range(6)}
    crit = {f"m{i}": float(i + 1) for i in range(6)}
    ranks, used = flowra.allocate(crit, shapes, 2000, gamma=1.0)
    total = sum(ranks[n] * 128 for n in ranks)
    assert total == sum(used.values())
    assert total <= 2000
    assert all(ranks[n] <= 64 for n in ranks)
    assert ranks["m5"] >= ranks["m0"]


def test_allocate_zero_criticality_gets_nothing():
    shapes = {"a": (8, 8), "b": (8, 8)}
    ranks, _ = flowra.allocate({"a": 0.0, "b": 5.0}, shapes, 100)
    assert ranks["a"] == 0
    assert ranks["b"] > 0


def test_allocate_max_rank_cap_and_infeasible_budget():
    shapes = {"a": (64, 64), "b": (64, 64)}
    ranks, used = flowra.allocate({"a": 1.0, "b": 1.0}, shapes, 100000, max_rank=3)
    assert max(ranks.values()) == 3
    ranks, used = flowra.allocate({"a": 1.0, "b": 1.0}, shapes, 10)
    assert ranks == {"a": 0, "b": 0}
    assert sum(used.values()) == 0


def test_budget_forms():
    assert flowra.budget_params({"budget": 0.01}, 1000000) == 10000
    assert flowra.budget_params({"budget": 5000}, 1000000) == 5000


def test_flow_magnitude_identity_and_turn():
    seg = torch.zeros(1, dtype=torch.long)
    flat = torch.tensor([[1.0, 0.0]])
    d = flowra.flow_magnitude(flat, flat.clone(), flat.clone(), seg, 1)
    assert d.item() == pytest.approx(0.0, abs=1e-6)
    prev, cur, nxt = (
        torch.tensor([[0.0, 0.0]]),
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[0.0, 2.0]]),
    )
    d = flowra.flow_magnitude(prev, cur, nxt, seg, 1)
    assert d.item() == pytest.approx(2.0, rel=1e-5)


def test_flow_magnitude_pools_by_sample():
    prev = torch.tensor([[0.0], [0.0]])
    cur = torch.tensor([[1.0], [2.0]])
    nxt = torch.tensor([[0.0], [3.0]])
    d = flowra.flow_magnitude(prev, cur, nxt, torch.tensor([0, 1]), 2)
    assert d[0].item() == pytest.approx(2.0)
    assert d[1].item() == pytest.approx(0.5)


def test_problems_accept_and_refuse():
    assert flowra.problems({"ALGO": "lora"}) == []
    assert flowra.problems({"ALGO": "lora", "FLOWRA": {}}) == []
    assert flowra.problems({"ALGO": "lora", "FLOWRA": False}) == []
    bad = flowra.problems(
        {"ALGO": "lokr", "FLOWRA": {"budget": 2.0, "batches": 0, "nope": 1}}
    )
    assert any("budget" in m for m in bad)
    assert any("batches" in m for m in bad)
    assert any("nope" in m for m in bad)
    assert any("ALGO" in m for m in bad)
    assert flowra.problems({"ALGO": "lora", "FLOWRA": {}, "INIT_FROM": "x"})


def test_ranks_file_roundtrip(tmp_path):
    ranks = {"layers.0.proj.q": 4, "layers.0.proj.k": 0}
    path = flowra.save_ranks(tmp_path, ranks, {"budget": 1})
    assert path.endswith(flowra.RANKS_FILE)
    assert flowra.load_ranks(tmp_path) == ranks
    assert flowra.load_body(tmp_path)["report"] == {"budget": 1}
    body = json.loads((tmp_path / flowra.RANKS_FILE).read_text(encoding="utf-8"))
    assert body["ranks"] == ranks


def test_flow_spec_reuse_rules():
    base = {
        "PRESET": "attn-mlp",
        "VARIANT": "base",
        "TRANSFORMER": "m.safetensors",
        "FLOWRA": {"budget": 1000, "batches": 32},
    }
    spec = flowra.flow_spec(base)
    assert flowra.flow_spec({**base, "FLOWRA": {"budget": 1000}}) == spec
    assert flowra.flow_spec({**base, "FLOWRA": {"budget": 2000}}) != spec
    assert flowra.flow_spec({**base, "FLOWRA": {"budget": 1000, "max_rank": 8}}) != spec
    assert flowra.flow_spec({**base, "PRESET": "attn"}) != spec


def test_load_ranks_missing(tmp_path):
    assert flowra.load_ranks(tmp_path) is None
