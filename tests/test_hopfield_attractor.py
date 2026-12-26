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

def test_six_layer_model_state_and_witness_shapes():
    from model import GPTConfig, GPTLanguageModel

    config = GPTConfig(block_size=16, n_layer=6, n_head=2, n_embd=32, dropout=0.0)
    model = GPTLanguageModel(config).eval()
    x = torch.randint(0, 256, (2, 16))
    logits, loss, states, layer_logits = model.forward_with_all_layers(x)
    assert logits.shape == (2, 16, 256)
    assert states.shape == (2, 6, 32)
    assert layer_logits.shape == (2, 6, 256)
    assert loss is None
    # The ordinary forward contract remains sequence-aligned for training.
    ordinary_logits, ordinary_loss = model(x, torch.randint(0, 256, (2, 16)))
    assert ordinary_logits.shape == (2, 16, 256)
    assert ordinary_loss.ndim == 0


def test_six_layer_soc_witness_intersection():
    from six_layer_soc import reveal_six_layer_witnesses

    logits = torch.full((6, 256), -10.0)
    # Every layer independently admits byte 42; layer-specific second choices differ.
    for layer in range(6):
        logits[layer, 42] = 10.0
        logits[layer, 50 + layer] = 9.0
    result = reveal_six_layer_witnesses(logits, top_k=2)
    assert result["status"] == "unique_collapse"
    assert result["candidate_ids"] == [42]
    assert result["remaining_candidates"] == 1
