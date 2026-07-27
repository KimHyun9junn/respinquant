# Implementation plan

## Decision

This repository starts with **pure ReSpinQuant**, not a hybrid with FlatQuant.
The baseline must establish whether EXAONE-4.5 benefits from layer-wise shared
orthogonal bases and low-rank residual alignment before adding any affine or
Kronecker component from FlatQuant.

## Phases

1. **Algebra and checkpoint contract — complete**
   - row-major rotation/fusion conventions;
   - polar-SVD rank-`r` residual approximation;
   - W4 reference quantizer and EXAONE metadata;
   - unit tests for exact full-rank reconstruction and linear fusion.
2. **EXAONE calibration graph — next**
   - wrap one decoder layer at a time;
   - place shared bases at attention/MLP residual boundaries;
   - retain only the active layer's dense rotations on GPU;
   - optimize cross-entropy on WikiText-2 calibration segments.
3. **Offline export**
   - fuse the learned bases into floating-point projection weights;
   - derive and save rank-`r` residual factors;
   - W4 quantize fused weights and pack them for vLLM.
4. **Serving integration**
   - add a `respinquant` vLLM plugin method;
   - execute only low-rank residual ops online;
   - compare PPL, greedy tokens, TTFT and TPOT to AWQ and FlatQuant W4A16.

## EXAONE memory constraint

EXAONE-4.5-33B has hidden size 5120 and 64 decoder layers.  One FP32 dense
hidden rotation is roughly 100 MiB before gradients or optimizer state.  A
naive all-layer, all-rotation optimizer would therefore be impractical beside
the 33B model.  Phase 2 must calibrate layer-by-layer, retaining only the
current layer's trainable rotations on GPU and freezing/exporting its result
before continuing.  This matches the existing FlatQuant operational model and
is a deployment constraint, not an optional optimization.

## Non-goals of the current milestone

- modifying an already packed FlatQuant checkpoint;
- claiming W4A16 quality before calibration and PPL evaluation;
- reusing FlatQuant's non-orthogonal diagonal scaling in the baseline.

