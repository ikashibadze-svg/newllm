import sys

import pytest
import torch

import build_hopfield_memory
import evaluate_hopfield
import hopfield_decode
import six_layer_decode
import stories
import train
from compare import benchmark, constrain, project
from six_layer_soc import reveal_six_layer_witnesses


def test_projection_matches_six_witness_reference():
    heads = train.RelationHeads(12)
    witnesses = torch.randn(3, 6, 256)
    con, both = constrain(
        heads, torch.tensor([0, 1, 255]), torch.randn(3, 12), witnesses
    )
    for i in range(3):
        soc = reveal_six_layer_witnesses(witnesses[i], 64)["candidate_ids"]
        assert set(both[i].nonzero().flatten().tolist()) == set(soc) & set(
            con[i].nonzero().flatten().tolist()
        )
    p = torch.randn(3, 256).softmax(1)
    assert torch.equal(project(p, torch.zeros_like(con)), p)
    assert torch.allclose(project(p, both).sum(1), torch.ones(3))


def test_pipeline(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    data = tmp_path / "text"
    stories.prepare(data)

    def call(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        module.main()

    def fit(name, variant, *args):
        call(
            train,
            "--data",
            data / "train.txt",
            "--val-data",
            data / "validation.txt",
            "--steps",
            3,
            "--width",
            24,
            "--batch-size",
            2,
            "--seq-len",
            16,
            "--variant",
            variant,
            "--out",
            tmp_path / name,
            "--eval-iters",
            1,
            *args,
        )

    fit("base.pt", "base", "--stop-at", 1)
    fit("base.pt", "base", "--resume")
    fit("continuous.pt", "base")

    def weights(name):
        return torch.load(tmp_path / name, weights_only=True)["model_state_dict"]

    a, b = weights("base.pt"), weights("continuous.pt")
    assert all(torch.equal(a[key], b[key]) for key in a)
    fit("con.pt", "con")
    report = benchmark(data, tmp_path, 17, 32)
    assert len(report["metrics"]) == 6
    assert 0 <= report["soc"]["correct_unique"] <= report["soc"]["unique"] <= 17
    ck = ["--checkpoint", tmp_path / "base.pt"]
    memory = tmp_path / "memory.npz"
    call(
        build_hopfield_memory,
        *ck,
        "--data",
        data / "train.txt",
        "--patterns",
        32,
        "--out",
        memory,
    )
    call(
        evaluate_hopfield,
        *ck,
        "--memory",
        memory,
        "--test-data",
        data / "test.txt",
        "--samples",
        17,
    )
    call(hopfield_decode, *ck, "--memory", memory, "--tokens", 2, "--prompt", "A")
    call(six_layer_decode, *ck, "--tokens", 2, "--prompt", "A")
    assert "GPT-only" in capsys.readouterr().out
    (data / "test.txt").write_bytes((data / "train.txt").read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        benchmark(data, tmp_path, 5, 5)


def test_english_stream(tmp_path):
    from english import prepare

    data = [{"text": text} for text in ["A story", " A  story ", "Another", "Last"]]
    prepare(data, tmp_path, dict(validation=1, test=1, train=1))
    assert (tmp_path / "test.txt").read_text().strip() == "Another"
    assert (tmp_path / "train.txt").read_text().strip() == "Last"
