# DoRA magnitude-direction collaborative reinforcement (`DORA_COLLAB`)

arXiv:3820915, *Breaking DoRA's Efficiency Ceiling*. DoRA splits a weight into a
magnitude `m` and a direction `V/||V||`; the paper observes that full fine-tuning's
magnitude and direction updates are strongly anti-correlated (`rho = -0.62` on
CLIP/Flickr30k) while DoRA's implicit coupling reaches only `-0.31`, and adds an explicit
loss that pulls the correlation to a target (`-0.55`). This page is what was built, the
five places the paper leaves a definition open, and what the term measures on MOSS-Image.

## The term

Per adapted layer, `dm = dora_scale - dora_scale_at_build` and `dn` the norm of the
low-rank update over the magnitude's own axis. A joint block's score is **one** Pearson
correlation over the concatenation of its layers' `dm` and `dn`; the block's loss is

```
lambda * (rho - target)^2,   lambda = weight * clip(1 + |rho - target| / kappa, lmin, lmax)
```

and a step adds the mean over the active blocks. Nothing about the gain is learned: it is
`detach`ed, so it is a controller constant (the paper's reading) and not a second knob the
optimiser can game.

Neither `BA` nor a merged weight is ever formed. `||(BA)_i||` is the diagonal of
`B (A A^T) B^T` (per output row) or `A^T (B^T B) A` (per input column), so a layer costs
O(out r^2) and the whole adapter a few milliseconds per step -- this is why the term is
affordable at all: **the weight is only read as factors, so a quantized or streamed base
pays nothing.**

A block is skipped (not scored as NaN) while either side has no spread. In practice that
is the first one or two steps: `lora_up` starts at zero, and with `SCHEDULE.warmup` the
first step moves nothing.

## What the paper leaves open

| question | paper | here | why |
| --- | --- | --- | --- |
| what `dV` is | `dV in R^{MxN}` | the low-rank update `BA` | `V(t) - V(0)` needs the merged weight (a full base read) every step, +2-3x step time |
| block aggregation | "aggregate all projection matrices" | concatenate `dm` / `dn` | one correlation over the block's channels; averaging per-matrix `rho` would let one matrix's noise cancel another's |
| reduction over blocks | sum | mean | the paper sums 12 LLM layers; a mean keeps `weight` independent of the 42-block depth. At the same `weight` the paper's sum is 42/12 = 3.5x this per-block pressure |
| the gain | "control gain" | `detach`ed | a controller constant should not be optimised |
| which axis | figure shows `m in R^{1xN}` | the magnitude's own length decides | the repo defaults to `wd_on_out=True` (per-output); a faithful paper config sets `ALGO_KWARGS={"wd_on_out": False}` |

## Measured on MOSS-Image

20 steps, SpectraTorrent, 512^2, 2 images/step, `attn-mlp` at r = 16 (252 layers in 42
blocks), bf16, `balanced`, RTX 3090. `DORA_COLLAB={"weight": 0}` (report only, `collab-p0`)
against the paper weight `0.01` (`collab-p1`), everything else identical.

| step | P0 `rho` | P1 `rho` | P1 `error` | P1 `gain` | P1 `collab_loss` |
| --- | --- | --- | --- | --- | --- |
| 3 | +0.0007 | +0.0008 | 0.551 | 2.00 | 6.1e-3 |
| 4 | +0.0018 | **-0.8054** | 0.255 | 2.00 | 1.3e-3 |
| 6 | +0.0010 | -0.4039 | 0.146 | 1.98 | 4.4e-4 |
| 10 | +0.0013 | -0.4777 | 0.073 | 1.72 | 1.1e-4 |
| 14 | +0.0014 | -0.5686 | 0.026 | 1.26 | 1.0e-5 |
| 20 | +0.0030 | -0.5546 | 0.014 | 1.14 | <1e-5 |

Three things this says.

1. **DoRA on MOSS-Image has no magnitude-direction correlation**: `rho` sits at +0.001
   (per-block std 0.007-0.009, min/max +-0.02) for every step of P0. The paper's premise
   is that DoRA is at `-0.31` and needs help toward `-0.62`; here it starts at zero, so the
   loss is a **larger** intervention than in the paper -- it drags a flat statistic to a
   target that was measured on a different model, task and modality.
2. **The term works and is strong**: P1 reaches the target band in ~10 steps and holds
   `-0.55 +- 0.02` to step 20, the gain relaxing from the `lmax` clip to 1.14 as the error
   shrinks. At `weight = 0.01` it is not a gentle regulariser on `dora_scale`; it is the
   dominant force on it (the Pearson gradient is O(1/(n sigma)), large against AdamW's
   normalised step).
3. **It did not disturb the task fit at this scale**: step-20 task loss 0.6222 (P1) vs
   0.6226 (P0), grad norm 0.56 vs 0.31. 20 steps proves wiring and numerics, not quality.

Step 4's `-0.805` is the controller overshooting before the gain backs off; it relaxes
without oscillation. Early values are noisy because AdamW moves `dora_scale` by roughly a
constant `+-lr`, so `dm`'s spread is small and sign-dominated at first.

**Cost**: 2.54 s/step (P1) against 2.46 (P0) in the steady state, i.e. **+3%**; DoRA's own
bypass is the expensive part of the run, not the term. The gain is clipped at `lmax` while
`|rho - target| > kappa` (0.1), which is the whole of P0.

## Knobs

`DORA_COLLAB` (`None` = off, `{}` = defaults, `{"weight": 0}` = report only):

| key | default | meaning |
| --- | --- | --- |
| `weight` | 0.01 | `lambda_base`; 0 keeps the diagnostics and adds nothing to the loss |
| `target` | -0.55 | `rho_target`, in (-1, 1) |
| `kappa` | 0.1 | deviation at which the gain doubles |
| `lmin` / `lmax` | 0.5 / 2.0 | the gain clip, applied before `weight` |

Needs `DORA=True`; refused for `ALGO="full"`, NaRA and `SORA_PRE_DIAG` (which replaces
DoRA). Metrics: `collab/rho`, `collab/rho_std`, `collab/rho_min`, `collab/rho_max`,
`collab/error`, `collab/gain`, `collab/lambda`, `collab/loss`, `collab/active`.

## What to run before trusting it

A quality A/B, not another smoke: `algo_dora` against `algo_dora_collab` at the same step
count, comparing `quality.jsonl` (SVIR / EK) and a sample grid. P0 says the statistic the
paper calls "weak coupling" is *absent* here, so the paper's own evidence does not predict
the sign of the effect. Layer-level intervention (the paper's second term,
`|rho - target| > delta`) is not implemented.