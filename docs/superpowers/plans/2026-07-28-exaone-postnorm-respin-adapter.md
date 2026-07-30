# EXAONE Post-Norm ReSpinQuant Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an EXAONE-4.5 text-decoder ReSpinQuant adapter that proves exact full-rank post-norm reparameterization before selecting latency-safe residual edges for 33B calibration and export.

**Architecture:** Keep the LLaMA paper path unchanged.  A new `exaone_adapter` path models the post-attention and post-MLP RMSNorm bridges explicitly during training.  Offline profiling measures the residual transition and norm-bridge ranks at each edge; deployment admits only edges whose combined rank meets the configured latency budget.

**Tech Stack:** PyTorch, Transformers EXAONE-4.5 classes, safetensors, pytest.

## Global Constraints

- Target only EXAONE-4.5 text decoder layers; never alter the vision encoder or MTP head.
- Preserve source logits at full residual/bridge rank before enabling W4 export.
- Default latency budget is `residual_rank + bridge_rank <= 32` for every enabled edge.
- Train one decoder layer at a time for 33B; do not retain all 64 dense 5120×5120 rotations on GPU.
- Non-admitted edges remain identity in export; a dense bridge is training/profiling-only and is forbidden in the inference artifact.

---

### Task 1: Exact post-norm bridge algebra

**Files:**
- Create: `src/respinquant/exaone_adapter.py`
- Create: `tests/test_exaone_adapter.py`

**Interfaces:**
- Produces `PostNormBridge.from_rotations(gamma, branch_rotation, output_basis)`.
- Produces `PostNormBridge.forward(unit_rms_branch_output)` with a dense full-rank training-only map.

- [ ] Write a failing test that `unit_rms(z @ R.T) @ bridge` equals `unit_rms(z) * gamma @ B.T` for orthogonal `R`, `B`, and non-uniform `gamma`.
- [ ] Run `pytest tests/test_exaone_adapter.py -v`; expect import failure.
- [ ] Implement the row-major bridge `R @ D @ B.T` after replacing the branch RMSNorm scale with unit RMS normalization.
- [ ] Run the focused test; expect PASS.

### Task 2: Tiny EXAONE decoder full-rank adapter

**Files:**
- Modify: `src/respinquant/exaone_adapter.py`
- Modify: `tests/test_exaone_adapter.py`

**Interfaces:**
- Produces `transform_exaone_for_respinquant(model, edge_states, rank, bridge_rank) -> nn.Module`.
- Wraps each decoder branch as `branch -> unit RMSNorm -> PostNormBridge -> residual add`.

- [ ] Write a failing two-layer grouped-query tiny EXAONE test that full residual and bridge ranks preserve logits.
- [ ] Run the focused test; expect failure because no EXAONE transform exists.
- [ ] Implement adapters for `q_proj/k_proj/v_proj/o_proj` and `gate_proj/up_proj/down_proj`, including per-head V/O R3 expansion.
- [ ] Run focused EXAONE tests; expect PASS.

### Task 3: Bridge/residual rank diagnostics and admission gate

**Files:**
- Modify: `src/respinquant/exaone_adapter.py`
- Modify: `src/respinquant/exaone.py`
- Modify: `tests/test_exaone_adapter.py`

**Interfaces:**
- Produces `EdgeDiagnostics(layer, branch, residual_rank, bridge_rank, total_rank, admitted)`.
- Produces `profile_exaone_edges(states, gamma, latency_rank_budget=32)`.

- [ ] Write failing tests for rank accounting and rejection when total rank exceeds 32.
- [ ] Run the focused test; expect import/assertion failure.
- [ ] Implement SVD energy diagnostics and edge admission; rejected edges export identity rotations.
- [ ] Run focused tests; expect PASS.

### Task 4: Streaming 33B calibration and benchmark runner

**Files:**
- Create: `src/respinquant/exaone_benchmark.py`
- Modify: `src/respinquant/cli.py`
- Create: `tests/test_exaone_benchmark.py`

- [ ] Write a failing test for representative-layer selection `(0, 16, 32, 63)` and JSON reporting of rejected edges.
- [ ] Run the focused test; expect import failure.
- [ ] Implement representative profiling, one-layer-at-a-time calibration/export, fixed token splits, and PPL/latency JSON.
- [ ] Run tiny benchmark tests and then the 33B command; record either measurement or explicit hardware-memory blocker.

### Task 5: Latency-safe W4 export

**Files:**
- Modify: `src/respinquant/export.py`
- Modify: `tests/test_export.py`

- [ ] Write a failing test that non-identity EXAONE export rejects dense/non-admitted bridges and saves admitted low-rank factors.
- [ ] Run focused export test; expect failure.
- [ ] Extend the metadata/artifact format with admitted edge factors only; retain current identity export behavior.
- [ ] Run `pytest -q`, focused ruff, and a streaming local-snapshot export verification.
