import torch

from respinquant.rotations import LearnableOrthogonalRotation, hadamard_matrix


def test_hadamard_is_orthogonal():
    matrix = hadamard_matrix(8)
    torch.testing.assert_close(matrix.T @ matrix, torch.eye(8))


def test_learnable_rotation_starts_orthogonal():
    rotation = LearnableOrthogonalRotation(8).matrix()
    torch.testing.assert_close(rotation.T @ rotation, torch.eye(8), atol=1e-5, rtol=1e-5)


def test_bfloat16_initialization_keeps_rotation_math_in_float32():
    """BF16 checkpoints must not force Cayley decomposition onto unsupported BF16 CPU math."""
    rotation = LearnableOrthogonalRotation(8, initial=hadamard_matrix(8, dtype=torch.bfloat16))

    assert rotation.matrix().dtype is torch.float32
    output = rotation(torch.ones(1, 8, dtype=torch.bfloat16))
    assert output.dtype is torch.bfloat16
