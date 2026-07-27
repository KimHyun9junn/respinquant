# Paper-faithful LLaMA ReSpinQuant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a paper-faithful LLaMA-3.2-1B W4A4 ReSpinQuant reference path and measure it on WikiText-2 before any EXAONE work.

**Architecture:** Keep the existing W4A16 prototype untouched. Add an isolated `paper_llama` path with complete per-layer rotation state, exact full-rank transformation tests, paper-style calibration, low-rank deployment residuals, and a deterministic W4A4 evaluation runner.

**Tech Stack:** Python 3.12, PyTorch, Transformers, datasets, pytest, safetensors.

## Global Constraints

- Target only Hugging Face pre-norm LLaMA models; first real model is `meta-llama/Llama-3.2-1B`.
- Use WikiText-2, 800 sampled train segments, 100 calibration steps, CE loss, Cayley optimizer, learning rate 15, and cosine scheduling.
- Use symmetric W4 GPTQ with fixed clipping plus asymmetric A4/KV4; report any implementation deviation in JSON.
- Keep the prototype files as a separately named W4A16 path.
- Do not claim paper reproduction or begin EXAONE work until rank-32 W4A4 diagnostics and PPL are produced.

---

### Task 1: Paper rotation state and Cayley optimizer

**Files:**
- Create: `src/respinquant/paper_llama/rotations.py`
- Create: `tests/test_paper_rotations.py`

**Interfaces:**
- Produces: `PaperRotationState(hidden_size, device)`, with `r1`, `r2`, `r3` orthogonal matrices initialized to the same Hadamard basis.
- Produces: `CayleySGD(parameters, lr)` and `cosine_learning_rate(step, total_steps, peak_lr)`.

- [ ] Write a failing test that all three initial matrices equal the normalized Hadamard matrix and remain orthogonal after one optimizer step.
- [ ] Run `pytest tests/test_paper_rotations.py -v`; expect import failure.
- [ ] Implement FP32 manifold parameters, tangent-space Cayley update, and cosine schedule.
- [ ] Run the focused test; expect PASS.
- [ ] Commit with `feat: add paper Cayley rotation state`.

### Task 2: Exact paper LLaMA transform

**Files:**
- Create: `src/respinquant/paper_llama/model.py`
- Create: `src/respinquant/paper_llama/hadamard.py`
- Create: `tests/test_paper_llama.py`

**Interfaces:**
- Consumes: `PaperRotationState`.
- Produces: `transform_paper_llama(model, rotations, residual_rank) -> nn.Module`.
- Produces: `PaperResidualDiagnostics` with edge name, `fro_delta`, and rank energy values.

- [ ] Write failing tiny-LLaMA tests for full-rank logit equivalence, tied embeddings, and value/output `R3` fusion.
- [ ] Run `pytest tests/test_paper_llama.py -v`; expect missing transform failure.
- [ ] Implement row-major equivalents of `R1.T @ Wv @ R3` and `R3.T @ Wo @ R2`, exact residual transitions, and Fast Hadamard attention paths.
- [ ] Add residual diagnostics from SVD of `T - I`; preserve FP32 factorization and model-dtype runtime factors.
- [ ] Run focused tests and `pytest -q`; expect PASS.
- [ ] Commit with `feat: add paper LLaMA rotation transform`.

### Task 3: Paper calibration loop

**Files:**
- Create: `src/respinquant/paper_llama/calibrate.py`
- Create: `tests/test_paper_calibrate.py`

**Interfaces:**
- Consumes: model, token batches, `PaperCalibrationConfig(steps=100, learning_rate=15.0)`.
- Produces: `PaperCalibrationReport(losses, rotations, diagnostics)`.

- [ ] Write a failing test that CE decreases on a deterministic tiny model and report diagnostics include ranks 8/16/32/64.
- [ ] Run `pytest tests/test_paper_calibrate.py -v`; expect import failure.
- [ ] Implement CE teacher-free calibration, Cayley updates, 100-step cosine schedule, and deterministic sampled batch selection.
- [ ] Run focused tests and `pytest -q`; expect PASS.
- [ ] Commit with `feat: add paper calibration loop`.

### Task 4: W4A4/KV4 reference quantization

**Files:**
- Create: `src/respinquant/paper_llama/quantize.py`
- Create: `tests/test_paper_quantize.py`

**Interfaces:**
- Produces: `FixedClipGPTQ(bits=4, group_size, clipping)` and `AsymmetricActivationQuantizer(bits=4)`.
- Produces: `quantize_paper_llama(model, calibration_batches) -> nn.Module`.

- [ ] Write failing tests for fixed clipping bounds, GPTQ reconstruction improving over RTN on a correlated linear fixture, and asymmetric A4/KV4 tensor ranges.
- [ ] Run `pytest tests/test_paper_quantize.py -v`; expect import failure.
- [ ] Implement Hessian collection, blockwise GPTQ error compensation, fixed clipping, activation hooks, and KV cache quantize/dequantize reference wrappers.
- [ ] Run focused tests and `pytest -q`; expect PASS.
- [ ] Commit with `feat: add W4A4 GPTQ reference quantization`.

### Task 5: Deterministic reproduction runner and report

**Files:**
- Create: `scripts/run_paper_llama_reproduction.py`
- Create: `tests/test_paper_runner.py`
- Create: `docs/paper-llama-reproduction.md`

**Interfaces:**
- Produces: JSON containing FP, RTN, GPTQ, global rotation, full-rank, and ranks 0/8/16/32/64 PPL plus calibration and residual diagnostics.

- [ ] Write a failing preflight test rejecting non-LLaMA models, missing CUDA, invalid rank, and missing model access.
- [ ] Run `pytest tests/test_paper_runner.py -v`; expect import failure.
- [ ] Implement fixed WikiText-2 segmentation, seed capture, benchmark matrix, JSON serialization, and explicit comparison with paper PPL 13.03.
- [ ] Run the tiny integration benchmark, then Llama-3.2-1B benchmark with the documented command.
- [ ] Run `pytest -q` and `ruff check .`; record exact output in the documentation.
- [ ] Commit with `feat: add paper reproduction runner`.
