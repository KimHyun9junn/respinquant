import torch

from respinquant.rotations import LearnableOrthogonalRotation, hadamard_matrix


def test_hadamard_is_orthogonal():
    matrix = hadamard_matrix(8)
    torch.testing.assert_close(matrix.T @ matrix, torch.eye(8))


def test_learnable_rotation_starts_orthogonal():
    rotation = LearnableOrthogonalRotation(8).matrix()
    torch.testing.assert_close(rotation.T @ rotation, torch.eye(8), atol=1e-5, rtol=1e-5)

