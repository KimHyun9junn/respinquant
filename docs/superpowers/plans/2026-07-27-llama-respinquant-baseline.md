# LLaMA ReSpinQuant Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a small-LLaMA W4A16 ReSpinQuant path before EXAONE adaptation.

**Architecture:** Store hidden states in learned orthogonal layer bases; fold bases and RMSNorm scales into LLaMA projection weights offline; replace only residual basis transitions with rank-`r` modules. Train rotations with fake W4 weights, then stream packed weights and residual factors to an artifact.

**Tech Stack:** Python 3.12, PyTorch, Transformers, Safetensors, pytest.

## Global Constraints

- Support LLaMA pre-RMSNorm decoder layers only in this milestone.
- Preserve full-precision logits at residual rank equal to hidden size.
- Quantize q/k/v/o/gate/up/down to symmetric per-output-channel W4; keep activations BF16.
- Do not modify FlatQuant checkpoints or claim EXAONE support.

---

### Task 1: LLaMA basis-aware decoder transform

**Files:**
- Create: `src/respinquant/llama.py`
- Create: `tests/test_llama.py`

**Interfaces:**
- Produces: `transform_llama_for_respinquant(model, rank: int) -> torch.nn.Module`
- Produces: `ReSpinLlamaDecoderLayer`

- [ ] Write a failing tiny-LLaMA logit-equivalence test with rank equal to hidden size.
- [ ] Run `pytest tests/test_llama.py::test_full_rank_transform_preserves_logits -v`; expect import failure.
- [ ] Implement basis folding for embedding, RMSNorm/qkv, `o_proj`, RMSNorm/gate-up/down, final RMSNorm/lm-head, and two residual transitions.
- [ ] Run the same test; expect PASS.
- [ ] Run all tests; expect PASS.

### Task 2: Fake-W4 rotation calibration

**Files:**
- Create: `src/respinquant/calibrate.py`
- Create: `tests/test_calibrate.py`

**Interfaces:**
- Produces: `calibrate_llama_rotations(model, token_batches, *, steps, learning_rate) -> CalibrationReport`

- [ ] Write a failing test that one calibration step returns finite loss and retains orthogonal matrices.
- [ ] Run it; expect import failure.
- [ ] Implement teacher-logit KL loss with fake W4 projection weights and Cayley rotations.
- [ ] Run the test and all tests; expect PASS.

### Task 3: ReSpinQuant LLaMA artifact export

**Files:**
- Modify: `src/respinquant/export.py`
- Modify: `src/respinquant/cli.py`
- Modify: `tests/test_export.py`

**Interfaces:**
- Produces: `export_respinquant_llama(model, output) -> Path`
- CLI: `respinquant llama-quantize MODEL OUTPUT --rank 32 --steps 100`

- [ ] Write a failing test asserting residual factor tensors and merged metadata are saved.
- [ ] Run it; expect missing exporter failure.
- [ ] Implement export and CLI command.
- [ ] Run export tests and all tests; expect PASS.

### Task 4: Real small-model smoke evaluation

**Files:**
- Create: `scripts/run_llama_smoke.py`
- Create: `docs/llama-smoke.md`

- [ ] Write a preflight test for model/config/layout validation.
- [ ] Run it; expect missing script/validator failure.
- [ ] Implement loading, calibration, export, greedy logits comparison, and JSON report.
- [ ] Run the tiny local-model smoke test and record command/output.
- [ ] Run all tests; expect PASS.
