"""DORA_COLLAB: the Gram-form update norms, the block Pearson, the deviation gain and
its wiring into the training step's loss."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from kohakumoss.adapters.collab import (
    axis_norms,
    block_of,
    build_collab,
    collab_problems,
    corr,
)
from kohakumoss.training.step import Prepared, TrainStep


class _Lyco(torch.nn.Module):
    """A DoRA module's trainable parts: a magnitude and the low-rank factors, `up`
    starting at zero exactly as LyCORIS/LoRA initialises it."""

    def __init__(self, out: int, inn: int, rank: int, on_out: bool = True):
        super().__init__()
        self.lora_up = torch.nn.Linear(rank, out, bias=False)
        self.lora_down = torch.nn.Linear(inn, rank, bias=False)
        torch.nn.init.zeros_(self.lora_up.weight)
        size = out if on_out else inn
        shape = (out, 1) if on_out else (1, inn)
        self.dora_scale = torch.nn.Parameter((torch.rand(size) + 1.0).reshape(shape))


class _Target:
    def __init__(self, path: str, lyco):
        self.path = path
        self.lyco = lyco


class _Set:
    def __init__(self, targets):
        self.targets = targets


def _snapshot(lyco) -> torch.Tensor:
    return lyco.dora_scale.detach().reshape(-1).clone()


def _term(*targets, weight: float = 0.01, **over):
    spec = {"weight": weight, **over}
    return build_collab({"DORA_COLLAB": spec}, _Set(list(targets)))


def _force(lyco, m0: torch.Tensor, on_out: bool = True, scale: float = 0.1):
    """An update whose magnitudes are distinct, and a magnitude that moves *against*
    them by a fixed slope: every block's rho comes out exactly -1."""
    up, down = lyco.lora_up.weight, lyco.lora_down.weight
    out, inn = up.shape[0], down.shape[1]
    with torch.no_grad():
        up.zero_()
        down.zero_()
        if on_out:
            up[:, 0] = torch.linspace(0.5, 1.5, out)
            down[0, 0] = 1.0
            norms = up[:, 0].clone()
        else:
            up[:, 0] = 1.0
            down[0, :] = torch.linspace(0.5, 1.5, inn)
            norms = down[0].abs().clone()
        lyco.dora_scale.copy_((m0 - scale * norms).reshape(lyco.dora_scale.shape))
    return norms


def _explicit(lyco, on_out: bool = True) -> torch.Tensor:
    delta = lyco.lora_up.weight.detach() @ lyco.lora_down.weight.detach()
    return delta.norm(dim=1) if on_out else delta.norm(dim=0)


class _Wrap:
    """Only the two factors, for `_explicit`."""

    def __init__(self, up, down):
        self.lora_up = SimpleNamespace(weight=up)
        self.lora_down = SimpleNamespace(weight=down)


def test_axis_norms_match_the_explicit_product():
    torch.manual_seed(0)
    up, down = torch.randn(37, 4), torch.randn(4, 23)
    for on_out in (True, False):
        assert torch.allclose(
            axis_norms(up, down, on_out), _explicit(_Wrap(up, down), on_out), atol=1e-5
        )


def test_corr_matches_the_reference_and_a_constant_is_zero():
    torch.manual_seed(1)
    x, y = torch.randn(64), torch.randn(64)
    want = torch.corrcoef(torch.stack([x, y]))[0, 1]
    assert torch.allclose(corr(x, y), want, atol=1e-6)
    assert float(corr(torch.ones(8), y[:8])) == 0.0


def test_block_of_reads_the_joint_block():
    assert block_of("layers.7.proj.ffn_down") == 7
    assert block_of("model.layers.41.attn.qkv") == 41
    with pytest.raises(ValueError, match="block-structured"):
        block_of("text_embedder.linear")


def test_a_fresh_adapter_is_inactive_and_not_a_nan():
    lyco = _Lyco(8, 4, 2)
    term = _term(_Target("layers.0.proj.q", lyco))
    loss, metrics = term.take()
    assert loss is None
    assert float(metrics["collab_active"]) == 0.0
    assert "collab_rho" not in metrics


def test_one_layer_rho_is_the_magnitude_against_the_update():
    lyco = _Lyco(8, 4, 2)
    m0 = _snapshot(lyco)
    term = _term(_Target("layers.3.proj.ffn_down", lyco))
    norms = _force(lyco, m0)
    loss, metrics = term.take()
    assert loss is not None and float(loss.detach()) > 0
    want = corr(lyco.dora_scale.detach().reshape(-1) - m0, norms)
    assert torch.allclose(metrics["collab_rho"], want, atol=1e-6)
    assert torch.allclose(metrics["collab_rho"], torch.tensor(-1.0), atol=1e-5)


def test_a_block_scores_the_concatenation_of_its_layers():
    a, b = _Lyco(6, 3, 2), _Lyco(6, 3, 2)
    m0a, m0b = _snapshot(a), _snapshot(b)
    term = _term(_Target("layers.2.proj.q", a), _Target("layers.2.proj.k", b))
    assert len(term.blocks) == 1
    _force(a, m0a, scale=0.1)
    _force(b, m0b, scale=0.3)
    _, metrics = term.take()
    dm = torch.cat([a.dora_scale.detach().reshape(-1) - m0a, _snapshot(b) - m0b])
    dn = torch.cat([_explicit(a), _explicit(b)])
    assert float(metrics["collab_active"]) == 1.0
    assert torch.allclose(metrics["collab_rho"], corr(dm, dn), atol=1e-6)


def test_the_input_axis_uses_column_norms():
    lyco = _Lyco(6, 5, 2, on_out=False)
    assert lyco.dora_scale.numel() == 5
    m0 = _snapshot(lyco)
    term = _term(_Target("layers.4.proj.ffn_up", lyco))
    _force(lyco, m0, on_out=False)
    _, metrics = term.take()
    want = corr(lyco.dora_scale.detach().reshape(-1) - m0, _explicit(lyco, False))
    assert torch.allclose(metrics["collab_rho"], want, atol=1e-6)


def test_the_gain_clips_and_scales_the_weight():
    lyco = _Lyco(8, 4, 2)
    m0 = _snapshot(lyco)
    term = _term(_Target("layers.0.proj.q", lyco), weight=0.01)
    _force(lyco, m0)
    _, metrics = term.take()
    # rho = -1, target -0.55: 1 + 0.45/0.1 = 5.5, clipped to lmax 2.0
    assert float(metrics["collab_gain"]) == pytest.approx(2.0)
    assert float(metrics["collab_lambda"]) == pytest.approx(0.02)


def test_a_fixed_gain_ignores_the_deviation():
    lyco = _Lyco(8, 4, 2)
    m0 = _snapshot(lyco)
    term = _term(_Target("layers.0.proj.q", lyco), lmin=1.0, lmax=1.0)
    _force(lyco, m0)
    _, metrics = term.take()
    assert float(metrics["collab_gain"]) == pytest.approx(1.0)


def test_weight_zero_reports_without_penalising():
    lyco = _Lyco(8, 4, 2)
    m0 = _snapshot(lyco)
    term = _term(_Target("layers.0.proj.q", lyco), weight=0.0)
    _force(lyco, m0)
    loss, metrics = term.take()
    assert loss is None
    assert "collab_rho" in metrics and "collab_loss" not in metrics


def test_the_loss_reaches_the_magnitude_and_both_factors():
    lyco = _Lyco(8, 4, 2)
    m0 = _snapshot(lyco)
    term = _term(_Target("layers.0.proj.q", lyco))
    _force(lyco, m0)
    loss, _ = term.take()
    assert loss is not None and loss.requires_grad
    loss.backward()
    grads = (lyco.dora_scale.grad, lyco.lora_up.weight.grad, lyco.lora_down.weight.grad)
    for name, grad in zip(("dora_scale", "lora_up", "lora_down"), grads):
        assert grad is not None, name
        assert float(grad.abs().sum()) > 0, name


def test_build_is_off_without_the_knob_and_without_targets():
    assert build_collab({}, _Set([])) is None
    assert build_collab({"DORA_COLLAB": None}, _Set([])) is None
    assert build_collab({"DORA_COLLAB": False}, _Set([])) is None
    assert build_collab({"DORA_COLLAB": {}}, _Set([])) is None


def test_build_refuses_a_path_without_a_block():
    with pytest.raises(ValueError, match="block-structured"):
        _term(_Target("proj.q", _Lyco(4, 4, 2)))


def test_build_refuses_a_target_without_a_magnitude():
    class _NoDora(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_up = torch.nn.Linear(2, 4, bias=False)
            self.lora_down = torch.nn.Linear(4, 2, bias=False)

    with pytest.raises(ValueError, match="no dora_scale"):
        _term(_Target("layers.0.proj.q", _NoDora()))


def test_validation_accepts_the_defaults_and_refuses_the_rest():
    ok = {"DORA": True, "ALGO": "lora", "DORA_COLLAB": {}}
    assert collab_problems(ok) == []
    assert collab_problems({"DORA_COLLAB": None}) == []
    assert collab_problems({"DORA": True, "DORA_COLLAB": {"nope": 1}})
    assert collab_problems({"DORA": False, "DORA_COLLAB": {}})
    assert collab_problems({"DORA": True, "ALGO": "full", "DORA_COLLAB": {}})
    assert collab_problems({"DORA": True, "NARA": True, "DORA_COLLAB": {}})
    for bad in (
        {"weight": -1},
        {"target": 1.0},
        {"target": -1.0},
        {"kappa": 0},
        {"lmin": -1},
        {"lmax": 0.1},
        {"lmin": 0.5, "lmax": 0.4},
        {"weight": True},
    ):
        assert collab_problems({"DORA": True, "ALGO": "lora", "DORA_COLLAB": bad}), bad


def test_the_step_adds_the_term_at_its_share():
    lyco = _Lyco(8, 4, 2)
    m0 = _snapshot(lyco)
    term = _term(_Target("layers.0.proj.q", lyco))
    _force(lyco, m0)
    step = TrainStep(
        backbone=lambda z, text, sigma, seq: z * 2.0,
        loss_fn=lambda pred, target, seg, weight, mask: (pred - target).pow(2).mean(),
        weighting=lambda sigma, weight: weight,
        sampler=SimpleNamespace(sample=lambda *args: None),
        normalizer=lambda total, denom: total / denom,
        autocast=lambda: contextlib.nullcontext(),
        device=torch.device("cpu"),
        collab=term,
    )
    assert step.composite
    seq = SimpleNamespace(n_img=2, seg_img=None)
    batch = SimpleNamespace(seq=seq)
    p = Prepared(
        z=torch.zeros(4),
        text=None,
        sigma=torch.zeros(2),
        seq=seq,
        target=torch.ones(4),
        weight=None,
        mask=None,
    )
    out = step._composite(batch, p, 2, 0)
    assert "collab_rho" in out.metrics
    assert float(out.metrics["collab_rho"]) < 0
    want = 0.5 + float(out.metrics["collab_loss"])
    assert float(out.loss.detach()) == pytest.approx(want, rel=1e-5)
