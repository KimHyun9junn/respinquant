# ReSpinQuant for EXAONE-4.5

An independent, research-oriented implementation of the core ReSpinQuant
algorithm for EXAONE-4.5 W4A16.  It is deliberately separate from the
FlatQuant runtime: a pre-packed FlatQuant checkpoint cannot have its online
transforms removed safely after the fact.

## Scope

The initial milestone implements and tests the mathematically critical pieces:

- learnable orthogonal rotations, initialized from a common Hadamard basis;
- extraction of a rank-`r` residual-basis correction from two rotations;
- exact offline fusion rules for `nn.Linear` weights and biases;
- symmetric per-output-channel W4 RTN quantization for an export prototype;
- an EXAONE-4.5 plan that names the two residual transitions per decoder layer.

The next milestone wires those pieces into a full calibration/training loop,
then exports a vLLM-compatible W4A16 checkpoint.  No existing FlatQuant packed
artifact is modified by this repository.

## Design

For a residual branch whose input and output bases are `R_in` and `R_out`, the
paper's column-vector transition is `R_out @ R_in.T`.  This repository uses
PyTorch row-major activations, so its equivalent is `T = R_in @ R_out.T`.
ReSpinQuant stores an offline rank-`r` approximation instead of a dense `D x D`
multiply:

```text
T_hat = I + Q @ (R_sub - I) @ Q.T
x T_hat = x + (x Q) @ (R_sub - I) @ Q.T
```

`Q` consists of the leading left singular vectors of `T - I`; `R_sub` is the
polar (nearest orthogonal) factor of `Q.T @ T @ Q`.

## Layout

```text
src/respinquant/rotations.py     orthogonal rotation parameterization
src/respinquant/residual.py      rank-r residual approximation and module
src/respinquant/fusion.py        offline linear-weight fusion rules
src/respinquant/quantization.py  W4 RTN reference quantizer
src/respinquant/exaone.py        EXAONE layer plan and export metadata
configs/                         reproducible experiment settings
tests/                           algebraic correctness tests
```

## Development

```bash
source /venv/main/bin/activate
cd /workspace/respinquant
pip install -e '.[dev]'
pytest
```

The default experiment specification is
[`configs/exaone45_33b_w4a16.yaml`](configs/exaone45_33b_w4a16.yaml).  It starts
with rank 32 and evaluates ranks 0/8/16/32.  These values are hypotheses for
EXAONE, not claims transferred from the LLaMA experiments in the paper.

The staged implementation and the EXAONE-33B memory constraint are documented
in [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

## Runnable W4 export baseline

The following produces a **streaming packed W4 RTN reference artifact** from a
local EXAONE Hugging Face snapshot. It does not load a second 33B model copy.

```bash
respinquant quantize /path/to/exaone-snapshot ./outputs/exaone45-33b-w4-reference
```

This is deliberately marked `rotation_mode: identity`. It validates the full
load → target selection → W4 quantize → pack → save path now. A non-identity
ReSpinQuant export is withheld until the EXAONE reordered-RMSNorm bridge is
implemented, because emitting a basis-mismatched model would be invalid.
