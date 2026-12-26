import torch

from hopfield_decode import retrieve_next_byte


class TinyMemory:
    def __init__(self):
        self.keys = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        self.values = torch.tensor([65, 66, 65])


def test_hopfield_retrieval_returns_normalized_byte_distribution():
    memory = TinyMemory()
    query = torch.tensor([1.0, 0.0])
    distribution, scores = retrieve_next_byte(query, memory, beta=10.0, top_k=3)
    assert distribution.shape == (256,)
    assert torch.isclose(distribution.sum(), torch.tensor(1.0))
    assert int(torch.argmax(distribution)) == 65
    assert scores.numel() == 3


def test_hopfield_top_k_limits_retrieval():
    memory = TinyMemory()
    distribution, scores = retrieve_next_byte(torch.tensor([1.0, 0.0]), memory, beta=10.0, top_k=1)
    assert scores.numel() == 1
    assert int(torch.argmax(distribution)) == 65
