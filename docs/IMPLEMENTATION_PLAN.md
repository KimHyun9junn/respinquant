# Implementation plan

## Decision

This repository starts with **pure ReSpinQuant**, not a hybrid with FlatQuant.
The baseline must establish whether EXAONE-4.5 benefits from layer-wise shared
orthogonal bases and low-rank residual alignment before adding any affine or
Kronecker component from FlatQuant.

## Implementation stages

### Stage 0 — execution environment gate

Before collecting an accuracy number, verify CUDA compute rather than only
`nvidia-smi` visibility:

```bash
python -c 'import torch; assert torch.cuda.is_available()'
```

The current instance fails this gate (`cuInit=100`, `NVIDIA_VISIBLE_DEVICES=void`),
so it must be restarted or replaced before a GPU benchmark is treated as valid.

### Stage 1 — algebra and checkpoint contract — complete

- row-major rotation/fusion conventions;
- polar-SVD rank-`r` residual approximation;
- W4 reference quantizer and EXAONE metadata;
- unit tests for exact full-rank reconstruction and linear fusion.

### Stage 2 — LLaMA pre-norm reference — implemented, awaiting GPU measurement

- use a standard Transformers LLaMA decoder, where RMSNorm precedes each
  attention/MLP branch as assumed by ReSpinQuant;
- calibrate shared orthogonal bases with teacher-logit KL and fake W4 weights;
- offline-merge bases into projections, keep rank-`r` residual corrections,
  and make a dense W4 round-trip model executable in PyTorch;
- evaluate next-token PPL on fixed WikiText-2 token segments.

Acceptance: TinyLlama-1.1B reports baseline and W4 PPL, calibration loss, and
rank on a CUDA-enabled instance. The present implementation and unit tests are
complete; the metric run is blocked only by Stage 0.

### Stage 3 — packed reference artifact

- serialize transformed LLaMA W4 tensors as packed signed INT4 plus per-output
  scales and residual `Q`/small-rotation factors;
- add a matching reference loader that dequantizes only for correctness tests;
- prove packed/dequantized logits match the dense W4 reference within tolerance.

Acceptance: a checkpoint directory can be created from Stage 2 rotations and
loaded by the repository's reference loader without relying on the original
floating-point model.

### Stage 4 — LLaMA serving integration

- implement a vLLM linear method for packed W4 projections;
- run only `x + (xQ)(R_sub-I)Q^T` residual corrections online;
- compare PPL, greedy tokens, TTFT, and TPOT against AWQ W4A16.

Acceptance: no dense `D x D` online transform remains in profiler traces.

### Stage 5 — EXAONE norm-bridge proof

- formalize EXAONE-4.5's reordered/post-RMSNorm residual layout;
- derive the norm bridge needed before moving a basis through its learned RMS
  scale; reject any transformation that is not algebraically or empirically
  justified;
- add an exact tiny-EXAONE test before calibrating a 33B checkpoint.

Acceptance: full-rank, unquantized transformation preserves tiny-EXAONE logits
within numerical tolerance.

### Stage 6 — EXAONE calibration graph

- wrap one decoder layer at a time;
- place shared bases at attention/MLP residual boundaries;
- retain only the active layer's dense rotations on GPU;
- optimize cross-entropy on WikiText-2 calibration segments.

### Stage 7 — EXAONE export and serving

- fuse the learned bases into floating-point projection weights;
- derive and save rank-`r` residual factors;
- W4 quantize fused weights and pack them for vLLM;
- add a `respinquant` vLLM plugin method and compare PPL, greedy tokens, TTFT,
  and TPOT to AWQ and FlatQuant W4A16.

## EXAONE memory constraint

EXAONE-4.5-33B has hidden size 5120 and 64 decoder layers.  One FP32 dense
hidden rotation is roughly 100 MiB before gradients or optimizer state.  A
naive all-layer, all-rotation optimizer would therefore be impractical beside
the 33B model. Stage 6 must calibrate layer-by-layer, retaining only the
current layer's trainable rotations on GPU and freezing/exporting its result
before continuing.  This matches the existing FlatQuant operational model and
is a deployment constraint, not an optional optimization.

## Non-goals of the current milestone

- modifying an already packed FlatQuant checkpoint;
- claiming W4A16 quality before calibration and PPL evaluation;
- reusing FlatQuant's non-orthogonal diagonal scaling in the baseline.
