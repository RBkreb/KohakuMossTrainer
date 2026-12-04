# Internals

How the parts work inside: for contributors, and for users who want to know what a knob
does on the device. Start from the [concepts](../concepts/README.md) and
[guides](../guides/README.md); come here for the design and its cost.

| area | page | content |
| --- | --- | --- |
| kernels | [kernel-dev.md](kernel-dev.md) | writing and registering a kernel backend |
| | [tuning.md](tuning.md) | planner, timed shortlist, tuning tables, prewarm, tuning windows |
| | [fp16.md](fp16.md) | precision rules of the block ops, error statistics, kernel or compile per problem |
| | [quant-kernels.md](quant-kernels.md) | int8 / fp8 weight-only frozen-base GEMMs; fp8 / MXFP8 compute (formats, recipes, kernels, selection) |
| memory | [offload.md](offload.md) | activation offload, weight streaming, gradient offload, CPU optimiser, text-encoder placement |
| | [sampling-memory.md](sampling-memory.md) | what a generate call holds on the device per phase (text encode, sampling, decode), and the placement that keeps sampling at or below training |
| | [checkpoints.md](checkpoints.md) | streaming checkpoint writes, memory and disk cost |
| | [reference-cycles.md](reference-cycles.md) | no reference cycle through a tensor holder: class-function slots, weak hooks and callbacks |
| text encoder | [text-encoder.md](text-encoder.md) | text-encoder ops and kernels, batched / packed encode, TextEncoderPlan, encode-ahead, quantization |
| encode feed | [encode-feed.md](encode-feed.md) | ENCODE_DEVICES: encoder processes on their own cards, fed by the main process, streaming ready batches to the training processes |
| adapters | [adapter-kinds.md](adapter-kinds.md) | the per-algorithm adapter records |
| | [adapter-binding.md](adapter-binding.md) | bound adapter forwards, kernel ops, autotuned ops, forward wrappers |
| | [adapter-nara.md](adapter-nara.md) | NaRA: the shared noise-conditioned hypernetwork, its context, state and exports |
| | [adapter-sora.md](adapter-sora.md) | SORA: Post-Ortho rotation and Pre-Diag base scale, their forwards, exports and cost |
| | [adapter-eva.md](adapter-eva.md) | EVA: activation-SVD calibration and input-factor initialisation |
| | [adapter-flowra.md](adapter-flowra.md) | FLowRA: flow-guided per-module rank allocation from a calibration pass before the adapter build |
| | [adapter-collab.md](adapter-collab.md) | DORA_COLLAB: the magnitude-direction correlation, the block loss, its five open definitions, cost and what it measures on MOSS-Image |
| training | [blockskip.md](blockskip.md) | DiT-BlockSkip: dynamic patch sampling, block skipping with precomputed residual features, the two-stage alignment contract, measured gain and quality warning |
| | [quality.md](quality.md) | QUALITY_CHECK: static SVIR + excess-kurtosis inspection of the Wdown factors at every checkpoint write |
| | [rank-check.md](rank-check.md) | RANK_CHECK: one-shot loraspectra spectral audit of the adapter at a chosen step |
| multi-GPU | [distributed-launch.md](distributed-launch.md) | process launch, store and backends (multi-GPU training is Linux-only; the CPU gloo self-checks also run on Windows) |
