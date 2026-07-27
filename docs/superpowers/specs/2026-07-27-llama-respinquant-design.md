# LLaMA ReSpinQuant baseline design

## Goal

Implement a small LLaMA pre-norm W4A16 ReSpinQuant baseline that can learn
layer-wise rotations, export a packed W4 checkpoint, and verify quality and
runtime behavior before adapting the method to EXAONE-4.5.

## Architecture

The hidden state is held in a layer-specific orthogonal basis. For each LLaMA
decoder layer, the attention and MLP branches have output bases `R_attn` and
`R_mlp`; the next branch input uses the preceding output basis. Input RMSNorm
scales and inverse input bases are folded into q/k/v and gate/up weights.
Output bases are folded into `o_proj` and `down_proj`. The residual additions
are replaced by rank-`r` transitions `I + Q(R_sub-I)Q^T`.

At rank `D`, the transformed full-precision LLaMA must match the original
logits. At lower ranks, the residual approximation is intentionally lossy and
is evaluated alongside W4 quantization. Training uses fake W4 per-output
channel quantization and teacher-logit cross entropy on calibration samples;
export writes the resulting packed W4 weights and residual factors.

## Scope

- Target model for the first end-to-end run: `meta-llama/Llama-3.2-1B` or a
  compatible locally cached LLaMA model.
- W4A16: symmetric per-output-channel W4 weights and BF16 activations/KV.
- Ranks: `0, 8, 16, 32`, default `32`.
- Full-rank equivalence is a mandatory unit test on a tiny randomly initialized
  LLaMA config; calibration quality is measured separately on the real model.

## Explicit non-goals

- EXAONE support in this milestone. Its post-RMSNorm residual order requires a
  separate norm-bridge design.
- Tensor-parallel serving and activation/KV quantization.
- Transforming an existing FlatQuant packed checkpoint.

## Error handling and validation

The LLaMA adapter rejects non-RMSNorm decoder layouts, hidden-size/rank
mismatches, biased linear projections, and attempts to export before all
decoder layers have residual factors. It writes `quant_method: respinquant`
and `rotation_mode: merged_low_rank_residual` only after those checks pass.

## Tests

1. A full-rank transformed tiny LLaMA produces logits equal to the original.
2. Rank zero residual modules are identities.
3. W4 export preserves all non-target tensors and packs every target tensor.
4. A model-level smoke test writes a ReSpinQuant artifact and reloads its
   metadata/factors without missing keys.

