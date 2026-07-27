# Paper-faithful LLaMA ReSpinQuant reference path

## Goal

Reproduce the ReSpinQuant paper's LLaMA-3.2-1B W4A4 evaluation as closely as
the published method permits, before adapting the method to EXAONE. The primary
comparison is WikiText-2 perplexity: the paper reports 13.03 for ReSpinQuant
and 9.76 for FP16. Exact equality is not guaranteed without the authors'
implementation and all undisclosed GPTQ/clipping details; every deviation must
be explicit in the generated report.

## Scope and boundaries

The existing `calibrate.py`/`pipeline.py` W4A16 implementation remains a
separate prototype. It must not be presented as the paper reproduction path.
The new path targets only pre-norm Hugging Face LLaMA models, beginning with
`meta-llama/Llama-3.2-1B`.

EXAONE support remains out of scope until this path has passed its LLaMA
validation gates. EXAONE's reordered RMSNorm/residual layout requires a
separate exact-reparameterization proof.

## Model transform

Implement a paper-specific LLaMA decoder representation with these trainable
orthogonal transforms per layer:

- `R1`: MHSA input and FFN output basis;
- `R2`: FFN input and MHSA output basis;
- `R3`: attention value/output internal basis;
- `R4` and `R5`: structured Fast Hadamard transforms on the attention paths,
  matching the SpinQuant protocol.

Projection fusion follows the paper's coordinate convention. In particular,
the value path includes `R1.T @ Wv @ R3`, while the attention output projection
includes `R3.T @ Wo @ R2`; the row-major PyTorch implementation must derive and
unit-test its transposed equivalent. RMSNorm scales, RoPE, Q/K invariants,
tied embedding/lm-head handling, and bias behavior are all checked explicitly.

At a full residual rank, the transformed full-precision model must reproduce
the source logits. At rank `r`, residual edges use `I + Q(R_sub - I)Q.T`, with
`Q` and the polar factor obtained from `T - I` after calibration.

## Calibration

Use common Hadamard initialization and a true Cayley manifold optimizer, not
the generic AdamW parametrization used by the prototype. Optimize causal
cross-entropy on 800 reproducibly sampled WikiText-2 train segments, for 100
steps with learning rate 15 and a cosine schedule, as specified in Appendix A.

Log, per residual edge:

- distance of each rotation from Hadamard initialization;
- `||T - I||_F`;
- rank-8/16/32/64 retained singular-value energy;
- dense-to-rank-`r` transition error.

These diagnostics are a deployment gate: rank-32 is only accepted if it gives
the expected low-rank concentration and does not materially regress the
full-rank quantized model.

## Quantization and evaluation

Use the paper's setting rather than the prototype's W4A16 RTN:

- symmetric W4 weights, GPTQ with fixed clipping;
- asymmetric A4 and KV4 quantization;
- identical WikiText-2 tokenizer, segmentation, and test-token accounting for
  every ablation.

The evaluation runner emits JSON for FP, RTN, GPTQ, global-rotation baseline,
full-rank ReSpinQuant, and ranks 0/8/16/32/64. It reports configuration,
seeds, calibration losses, PPL, and low-rank diagnostics. Packed deployment is
not claimed until a reference loader reproduces dense-reference logits.

## Verification gates

1. Unit tests prove full-rank FP logit equivalence for a tiny LLaMA including
   tied embeddings and attention-internal transforms.
2. Tests verify Hadamard/Cayley initialization and residual approximation
   diagnostics.
3. A tiny-model integration test exercises W4A4/KV4 packing and reference
   reload.
4. The real LLaMA-3.2-1B runner publishes all ablations from the same fixed
   WikiText-2 split.
5. Compare the resulting W4A4 rank-32 PPL with the paper's 13.03. If it is not
   near that value, report the measured delta and the first failed diagnostic;
   do not proceed to EXAONE.
