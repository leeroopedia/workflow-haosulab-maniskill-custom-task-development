"""Tests for randomization utilities."""

import torch

from src.utils.randomization import sample_uniform_xy


def test_sample_uniform_xy_shape():
    """Output should have correct shape."""
    result = sample_uniform_xy(batch_size=10)
    assert result.shape == (10, 3)


def test_sample_uniform_xy_z_value():
    """Z coordinate should be the specified fixed value."""
    result = sample_uniform_xy(batch_size=5, z=0.05)
    assert (result[:, 2] == 0.05).all()


def test_sample_uniform_xy_within_range():
    """XY values should be within the specified range."""
    result = sample_uniform_xy(
        batch_size=1000,
        x_range=(-0.2, 0.2),
        y_range=(-0.3, 0.3),
    )
    assert (result[:, 0] >= -0.2).all()
    assert (result[:, 0] <= 0.2).all()
    assert (result[:, 1] >= -0.3).all()
    assert (result[:, 1] <= 0.3).all()


def test_sample_uniform_xy_different_samples():
    """Consecutive calls should produce different samples."""
    a = sample_uniform_xy(batch_size=10)
    b = sample_uniform_xy(batch_size=10)
    # With overwhelming probability, these should differ
    assert not torch.allclose(a, b)
