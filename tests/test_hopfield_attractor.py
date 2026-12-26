import torch

from hopfield_attractor import attractor_retrieve, hopfield_energy


def test_hopfield_attractor_recovers_stored_pattern():
    patterns = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    values = torch.tensor([65, 66, 67])
    query = torch.tensor([0.95, 0.05, 0.0])
    state, distribution, diagnostics = attractor_retrieve(query, patterns, values, beta=20, steps=20)
    assert torch.isfinite(state).all()
    assert torch.isclose(distribution.sum(), torch.tensor(1.0), atol=1e-6)
    assert int(distribution.argmax()) == 65
    assert diagnostics["iterations"] > 0


def test_hopfield_energy_is_finite():
    patterns = torch.eye(3)
    query = torch.tensor([1.0, 0.0, 0.0])
    assert torch.isfinite(hopfield_energy(query, patterns, beta=5))
