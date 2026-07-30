import torch

from respinquant.paper_llama.rotations import (
    CayleySGD,
    PaperRotationState,
    cosine_learning_rate,
)


def test_paper_rotations_start_at_common_hadamard_and_stay_orthogonal():
    state = PaperRotationState(8, device=torch.device("cpu"))
    r1, r2, r3 = state.matrices()
    torch.testing.assert_close(r1, r2)
    torch.testing.assert_close(r2, r3)
    torch.testing.assert_close(r1.T @ r1, torch.eye(8), atol=1e-6, rtol=1e-6)

    optimizer = CayleySGD(state.parameters(), lr=0.1)
    loss = -state.r1_matrix()[0, 0]
    loss.backward()
    optimizer.step()
    updated = state.r1_matrix()

    assert not torch.allclose(updated, r1)
    torch.testing.assert_close(updated.T @ updated, torch.eye(8), atol=1e-5, rtol=1e-5)


def test_cosine_schedule_starts_at_peak_and_ends_at_zero():
    assert cosine_learning_rate(0, 100, 15.0) == 15.0
    assert cosine_learning_rate(100, 100, 15.0) == 0.0


def test_cayley_optimizer_discards_non_skew_tangent_gradient():
    state = PaperRotationState(8, device=torch.device("cpu"))
    optimizer = CayleySGD(state.parameters(), lr=0.1)

    # A symmetric perturbation is not a tangent direction on O(n), so it must
    # not become optimizer state for a Cayley rotation.
    loss = state.r1.coordinates.sum()
    loss.backward()
    optimizer.step()

    torch.testing.assert_close(state.r1.coordinates, torch.zeros((8, 8)))
