# FLowRA: flow-guided rank allocation

FLowRA (MDPI Mach. Learn. Knowl. Extr. 2026, 8, 389) assigns each adapted module
its own rank **before training** from a calibration pass on the frozen base: a
flow-change descriptor of the block's hidden-state trajectory (velocity x acceleration
x directional alignment), fused with the output-gradient norm and the weight's
Frobenius norm into a criticality `C = |D| * ||grad_h L|| * ||W||_F`, then a greedy
integer allocation under a trainable-parameter budget. This integration ports the
**static module-level** variant: allocation happens once, ranks never change during
training, and adapters keep the standard LoRA factors (no FlowInit-style
initialisation; EVA can still run after it).

## Knob

```python
FLOWRA = {"budget": 0.0087, "batches": 32, "gamma": 1.0, "max_rank": None}
# {} = these defaults; None / False = off
```

- `budget`: a fraction of the base model's parameter count (the paper's unit, 0.87%
  in their default) when below 1, else an absolute adapter-parameter count. One rank
  costs `m + n` of its module; the allocator caps each module at `min(m, n)` and
  `max_rank`.
- `batches`: calibration batches, through the run's own timestep sampler and loss
  (one forward + backward per batch).
- `gamma`: allocation exponent (`1` = proportional to criticality).

`ALGO` must be `"lora"` / `"locon"` (per-module dims are realised through LyCORIS's
`name_algo_map` with `alpha = ALPHA / DIM * rank`, i.e. the module keeps the run's
effective `ALPHA / DIM` scale). `INIT_FROM` is refused: the ranks set the adapter
shapes a run trains. `DIM` stays as the alpha ratio denominator. DoRA composes (its
magnitude is rank-independent), and so does NaRA (`NARA = True`): the shared
hypernetwork is sized by the largest rank and each module reads its leading `r x r`
core block. LoKr / LoHa are refused — the per-rank budget is LoRA's `m + n`
parameterisation.

## Where it runs

`training/build/flowra_calibrate.calibrator_for` is passed into
`training.build.model.build_model` as its `profile` callback, which the build calls
**between the bound base model and the adapter build** — the only place ranks can
still set module shapes:

1. The preset's targets are enumerated once as rank-1 LoRA modules (LyCORIS
   matching), restricted to the joint blocks (`layers.N.proj.*`; presets with text /
   modulation / head targets are refused).
2. The backbone is re-bound with the fused kernels cleared
   (`OpSet.fused = {}`), so every target module's own forward runs during profiling;
   with a fused `linear_qk_rope` / `linear_situ` / `linear_gated_residual` kernel the
   module forward is bypassed and no per-module output would exist to hook.
3. Per batch: `step.noise` (the run's sampler / noise streams) -> forward under the
   run's autocast -> the training loss -> backward. Base parameters are frozen; each
   target output is detached, re-required and hooked (function-preserving leaf
   injection), so backward stops at the targets and per-sample `||grad_h L||` is
   `index_add`-reduced over `seq.seg_joint`.
4. Block states come from the existing `JointBlock.bind_write_taps`
   (`(out, x, r)` per sub-layer): the trajectory is
   `[in0, mid0, out0, mid1, out1, ...]`, attention targets are centred on `mid_l`,
   FFN targets on `out_l`, and the descriptor is computed per sample over the packed
   token axis (host fp16 copies; the taps are restored afterwards).
5. Criticality -> `adapters/flowra.allocate` (the paper's proportional + greedy
   heap) -> ranks; every path (including rank 0 = not adapted) is written to
   `<run>/flowra_ranks.json` with the per-path criticality report.

Rank 0 profiles and releases the ranks through the rank-0 store gate; other ranks
receive the same JSON. `RESUME` loads `flowra_ranks.json` instead of profiling again
(the checkpoint's tensor shapes fix the ranks). A fresh run in a directory whose
`flowra_ranks.json` records the same allocation knobs (preset / variant /
transformer / budget / gamma / max_rank — `batches` is not one: the ranks are the
artifact) reuses the file too; delete it to force a recalibration. The file is
written before the adapters build, so a run directory with checkpoints always has
it.

## Realisation

`AdapterConfig.ranks` (per module path, 0 = dropped) is read from `FLOWRA_RANKS` by
`config_from_knobs`; `apply` builds the preset's modules with one
`name_algo_map` entry per path (`dim = rank`, `alpha = rank * ALPHA / DIM`), drops
rank-0 modules before binding, and raises when the preset's matched paths and the
rank table disagree. Checkpoints / exports see ordinary per-layer LyCORIS factors:
`fused_lora` (ComfyUI fused qkv) already concatenates heterogeneous ranks block-
diagonally, and the inference path rebuilds modules from the state file's own
shapes. With `NARA = True` the shared hypernetwork is sized by `max(ranks)`; a state
file records the nominal `dim` and the `ranks`, and `nara/load.py` rebuilds the hyper
at the largest rank.

## Not ported

- Dynamic rank refinement (re-allocation every ~100 steps): resizing LyCORIS
  factors mid-run against the autotuned kernels, optimiser state, EMA and compile
  guards is a separate feature; the paper's ablation puts it at ~2 points on GLUE.
- Block-level (sub-matrix) allocation: the paper's main experiments are module
  level, and LyCORIS LoRA cannot express per-block ranks.
- Polymorphic adapter selection and multi-adapter composition (TIES etc.): the
  framework's adapter kind is one per run, and composition lives outside training.

## Cost

`batches` x (forward + backward) on the frozen base plus one fp32 weight-norm pass
per target, all before the first training step. The descriptor is folded at the next
block's tap with the block states left on the device (the checkpointed forward's
recompute pass is skipped; only per-target scalar sums accumulate, one host copy at
the end). What remains per batch is the composed (unfused) forward + backward under
weight streaming — about 2-3x a training step of the same batch, because the fused
`linear_qk_rope` / `linear_situ` / `linear_gated_residual` kernels are cleared so
every target module's own forward runs: a measured 2-batch profile (a 42-block
bf16 base, 1.1k-token batches, 4060) took 17.5 s, the weight-norm pass under 1 s.
The earlier host-copy tap design measured 19.2 s/batch at 4.4k tokens on the 3090
(90 batches = 29 min: 126 GPU->CPU syncs per forward doubled by the checkpoint
recompute, plus per-target host syncs in the gradient hooks). The first run with
per-module ranks also pays the adapter kernel prewarm for every distinct rank shape
(hundreds of new tuning problems; stored in the tuning table, later runs reuse
them). `tests/adapters/test_flowra.py` covers the allocator and descriptor
model-free; a real 2-step smoke with `PRESET="attn-mlp"` exercises profiling,
per-rank build, sampling and the fused-qkv export.