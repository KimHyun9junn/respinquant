# Paper LLaMA W4A4 Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete a differentiable, paper-structured LLaMA ReSpinQuant W4A4 reference path and report its fixed WikiText-2 PPL against the paper's 13.03 value.

**Architecture:** Keep `respinquant.calibrate` and its W4A16 materializer unchanged as the legacy prototype.  Build the paper path entirely under `respinquant.paper_llama`: the calibration model computes R1/R2/R3-fused parameters using `torch.func.functional_call` on every forward pass; export is the only phase that materializes weights and low-rank residuals.  R4/R5 are stateless structured Hadamard transforms in the attention data path.  Quantization is a correctness-first, dequantized PyTorch reference runtime whose artifact metadata records every deviation from a deployment kernel.

**Tech Stack:** Python 3.10+, PyTorch 2.5+, Transformers, datasets, pytest, safetensors.

## Global Constraints

- Support only Hugging Face pre-norm LLaMA `LlamaForCausalLM` models, beginning with `meta-llama/Llama-3.2-1B`.
- Preserve all existing W4A16 modules and their public API.
- Train rotations in FP32 from a common normalized Hadamard matrix; all rotation matrices must remain orthogonal within test tolerance.
- Calibrate on causal cross-entropy for 100 steps with peak LR 15.0 and the exact per-step cosine value `15 * (1 + cos(pi * step / 100)) / 2`.
- Quantize W4 symmetrically with fixed clipping and GPTQ error compensation; quantize activations and KV tensors asymmetrically to four bits.
- Emit PPL from one fixed WikiText-2 token split for every ablation and report `ppl_delta_from_paper_13_03`; never claim equivalence merely from a similar result.

---

### Task 1: Make paper rotations true Cayley-manifold parameters

**Files:**
- Modify: `src/respinquant/paper_llama/rotations.py`
- Modify: `tests/test_paper_rotations.py`

**Interfaces:**
- Produces `CayleySGD(parameters, lr)` that updates a skew-symmetric tangent parameter via a Cayley retraction.
- Produces `PaperRotationState(hidden_size, device)` exposing `r1_matrix()`, `r2.matrix()`, `r3.matrix()`, `r4`, and `r5`.

- [ ] **Step 1: Write failing optimizer tests** for orthogonality after multiple nonzero gradient updates and for each scheduled LR at steps 0, 50, and 100.
- [ ] **Step 2: Run** `pytest tests/test_paper_rotations.py -v`; verify the new assertions fail because `CayleySGD` is currently plain SGD.
- [ ] **Step 3: Implement** a parameter-group optimizer that projects each gradient to the skew tangent and applies `R <- R (I - eta A / 2)^-1 (I + eta A / 2)`, retaining FP32 state.
- [ ] **Step 4: Run** `pytest tests/test_paper_rotations.py -v`; verify all rotation tests pass.

### Task 2: Add R4/R5 Fast Hadamard attention transforms

**Files:**
- Create: `src/respinquant/paper_llama/hadamard.py`
- Modify: `src/respinquant/paper_llama/rotations.py`
- Modify: `tests/test_paper_llama.py`

**Interfaces:**
- Produces `fast_hadamard(x: Tensor) -> Tensor` and `HadamardAttentionTransform(head_dim: int)`.
- Consumes LLaMA Q/K/V and attention-output tensors; applies normalized R4/R5 transforms only on dimensions supported by the transform and fails clearly otherwise.

- [ ] **Step 1: Write failing tests** that the transform is self-inverse, norm preserving, and leaves tiny-LLaMA logits unchanged when inserted as an exact pair.
- [ ] **Step 2: Run** `pytest tests/test_paper_llama.py -v`; verify imports/tests fail before implementation.
- [ ] **Step 3: Implement** butterfly Fast Hadamard without building a dense matrix; pair it on the V/O path and Q/K path so attention scores and outputs preserve the full-precision function.
- [ ] **Step 4: Run** `pytest tests/test_paper_llama.py -v`; verify full-rank/tied-weight equivalence plus R4/R5 tests pass.

### Task 3: Build the differentiable R1/R2/R3 calibration graph

**Files:**
- Create: `src/respinquant/paper_llama/calibrate.py`
- Create: `src/respinquant/paper_llama/dynamic_model.py`
- Modify: `src/respinquant/paper_llama/model.py`
- Modify: `tests/test_paper_calibrate.py`

**Interfaces:**
- Produces `PaperCalibrationConfig(steps=100, learning_rate=15.0, seed=0)`.
- Produces `calibrate_paper_llama(model, token_batches, config) -> PaperCalibrationReport` with CE losses, final `PaperRotationState`s, and residual diagnostics.
- Uses `functional_call(module, fused_parameter_dict, args, kwargs, strict=False)` for Q/K/V/O and gate/up/down projections every student forward.

- [ ] **Step 1: Write failing tests** asserting nonzero CE gradients reach every R1/R2/R3 coordinate, losses are finite, and the report records exactly the configured number of scheduler steps.
- [ ] **Step 2: Run** `pytest tests/test_paper_calibrate.py -v`; verify the test fails because the module is absent.
- [ ] **Step 3: Implement** dynamic LLaMA wrappers: fuse R1 into attention inputs, R2 into attention outputs/MLP inputs, R3 between V and O, preserve RMSNorm/bias/tied-embedding semantics, and optimize only rotations with CE.
- [ ] **Step 4: Apply** `cosine_learning_rate(step, config.steps, config.learning_rate)` before each Cayley step and sample the calibration batch with a seeded deterministic iterator.
- [ ] **Step 5: Run** `pytest tests/test_paper_calibrate.py -v`; verify all focused tests pass.

### Task 4: Materialize low-rank residuals and diagnostics

**Files:**
- Modify: `src/respinquant/paper_llama/model.py`
- Modify: `tests/test_paper_llama.py`

**Interfaces:**
- Produces `PaperResidualDiagnostics(edge, fro_delta, retained_energy, approximation_error)` for ranks 8/16/32/64, clamped to hidden size.
- Produces `materialize_paper_llama(model, rotations, residual_rank) -> nn.Module` whose full-rank function matches the source before weight quantization.

- [ ] **Step 1: Write failing tests** for exact rank-hidden-size logits, monotonic retained energy, and the rank-0 identity residual behavior.
- [ ] **Step 2: Run** `pytest tests/test_paper_llama.py -v`; verify the missing diagnostic/materialization behavior fails.
- [ ] **Step 3: Implement** FP32 SVD/polar residual extraction for R1-to-R2 and R2-to-next-R1 edges; store runtime factors in model dtype and attach serializable diagnostics.
- [ ] **Step 4: Run** `pytest tests/test_paper_llama.py -v`; verify all transform tests pass.

### Task 5: Implement fixed-clipping W4 GPTQ and A4/KV4 reference quantizers

**Files:**
- Create: `src/respinquant/paper_llama/quantize.py`
- Create: `tests/test_paper_quantize.py`

**Interfaces:**
- Produces `FixedClipGPTQ(bits=4, group_size=128, clipping=...)` with `collect(module, input)` and `quantize(weight)`.
- Produces `AsymmetricTensorQuantizer(bits=4)` with `quantize_dequantize(tensor)` and integer range `[0, 15]`.
- Produces `quantize_paper_llama(model, calibration_batches, config) -> nn.Module` for dequantized W4A4/KV4 reference execution.

- [ ] **Step 1: Write failing tests** for clipping bounds, a correlated linear fixture where GPTQ reconstruction NLL/MSE is no worse than RTN, and exact asymmetric A4/KV4 integer ranges.
- [ ] **Step 2: Run** `pytest tests/test_paper_quantize.py -v`; verify failure from missing module.
- [ ] **Step 3: Implement** activation Gram/Hessian collection with numerical damping, sequential column-wise GPTQ compensation, fixed clipping before quantization, and fake-quant wrappers around activations/KV cache tensors.
- [ ] **Step 4: Run** `pytest tests/test_paper_quantize.py -v`; verify focused tests pass.

### Task 6: Add fixed-split benchmark runner and PPL report

**Files:**
- Create: `src/respinquant/paper_llama/benchmark.py`
- Modify: `src/respinquant/cli.py`
- Create: `tests/test_paper_benchmark.py`
- Create: `docs/paper-llama-w4a4-reproduction.md`

**Interfaces:**
- Produces `run_paper_llama_benchmark(...) -> dict` containing FP, RTN, GPTQ, global, full-rank, and ranks 0/8/16/32/64 results with `cross_entropy`, `perplexity`, `token_count`, configuration, and `ppl_delta_from_paper_13_03`.
- Adds `respinquant paper-benchmark MODEL OUTPUT_JSON` with explicit seed, split, device, and calibration overrides.

- [ ] **Step 1: Write failing tests** for stable tiny-model JSON schema, PPL delta calculation, rejected non-LLaMA model, and invalid rank/configuration errors.
- [ ] **Step 2: Run** `pytest tests/test_paper_benchmark.py -v`; verify missing runner failure.
- [ ] **Step 3: Implement** reproducible WikiText-2 segmentation (800 train calibration segments and disjoint test segments), ablation execution, JSON-safe diagnostics, and an explicit “not comparable” reason for unavailable variants.
- [ ] **Step 4: Run** the tiny benchmark test, `pytest -q`, and `ruff check .`; verify all pass.
- [ ] **Step 5: Run** the documented Llama-3.2-1B CUDA command; record actual PPL and delta, or the precise environmental/model-access blocker, in the JSON and documentation.

### Task 7: End-to-end verification

**Files:**
- Modify: `README.md`
- Modify: `docs/paper-llama-w4a4-reproduction.md`

- [ ] **Step 1: Run** `pytest -q` and `ruff check .` from the repository root; fix only failures attributable to this paper path.
- [ ] **Step 2: Inspect** the benchmark JSON and ensure each required ablation declares a measurement or an explicit unavailable reason.
- [ ] **Step 3: Document** the exact model revision, package versions, CUDA availability, seeds, commands, measured PPL, paper delta, and known deviations from the paper.
