import torch

from model import GPTConfig, GPTLanguageModel, count_parameters


def test_forward_shapes_and_loss():
    config = GPTConfig(vocab_size=256, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = GPTLanguageModel(config)
    x = torch.randint(0, 256, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 256)
    assert loss is not None and torch.isfinite(loss)


def test_parameter_count_is_positive():
    model = GPTLanguageModel(GPTConfig(n_layer=1, n_head=2, n_embd=32, block_size=16))
    assert count_parameters(model) > 0


def test_generate_length():
    config = GPTConfig(vocab_size=256, block_size=16, n_layer=1, n_head=2, n_embd=32, dropout=0.0)
    model = GPTLanguageModel(config)
    prompt = torch.tensor([[65, 66, 67]])
    output = model.generate(prompt, max_new_tokens=4)
    assert output.shape == (1, 7)
