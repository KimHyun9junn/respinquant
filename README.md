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

The LLaMA pre-norm baseline now also includes a differentiable fake-W4
calibration loop and an offline materializer.  It is intentionally separate
from FlatQuant: no existing FlatQuant packed artifact is modified by this
repository.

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
src/respinquant/llama.py         exact LLaMA basis reparameterization
src/respinquant/calibrate.py     fake-W4 rotation calibration
src/respinquant/pipeline.py      offline merge and W4 reference runtime
src/respinquant/evaluate.py      deterministic causal-LM perplexity helper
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

## LLaMA ReSpin W4 smoke benchmark

The following is the first paper-shaped validation: a real pre-norm LLaMA
checkpoint is calibrated on WikiText-2 tokens, then transformed offline and
evaluated as a dense W4 round-trip reference runtime.  It intentionally
measures accuracy before adding a packed-int4/vLLM kernel.

```python
import copy
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from respinquant.calibrate import calibrate_llama_rotations
from respinquant.evaluate import evaluate_token_batches
from respinquant.pipeline import materialize_llama_w4

name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
device = "cuda"
tokenizer = AutoTokenizer.from_pretrained(name)
reference = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train[:64]")
ids = tokenizer("\n".join(t for t in rows["text"] if t.strip()), return_tensors="pt").input_ids[0]
calibration = [ids[:64].unsqueeze(0), ids[64:128].unsqueeze(0)]
report = calibrate_llama_rotations(copy.deepcopy(reference), calibration, rank=32, steps=2, learning_rate=2e-4)
w4 = materialize_llama_w4(reference, report.rotation_matrices, rank=32).to(device).eval()
print(evaluate_token_batches(w4, [ids[128:256].unsqueeze(0)]))
```

`materialize_llama_w4` is directly runnable by ordinary Transformers/PyTorch
because it dequantizes W4 weights into dense tensors after the integer round
trip.  The packed deployment artifact and matching vLLM runtime are a separate
next step; it would be incorrect to label this reference model as vLLM-ready.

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
