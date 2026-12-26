import math

import torch

from con import ConDelta, ConMedium, linear_relation
from soc import SOCRevelation, recover_affine_mod, recover_affine_gf2, apply_affine_gf2
from v6 import divergence, macroscopic_projection
from l52 import Intent, select_intent, canonical_certificate, render_template


def test_con_unique_closure_and_query_projection():
    domains = {"u": range(4), "v": range(4), "w": range(7)}
    add = linear_relation("add", "u", "v", "w", domains, a=1, b=1, c=-1)
    medium = ConMedium(domains, [add])
    result = medium.close(boundary={"u": 2, "v": 3}, query=["w"])
    assert result.status == "unique_closure"
    assert result.query_values == ((5,),)


def test_con_conflict_and_multi_closure():
    domains = {"x": range(3), "y": range(3)}
    relation = ConDelta.from_predicate("equal", ("x", "y"), domains, lambda x, y: x == y)
    medium = ConMedium(domains, [relation])
    assert medium.close(boundary={"x": 0, "y": 2}).status == "conflict"
    # With no boundary, equality leaves (0,0), (1,1), and (2,2): three closures.
    result = medium.close()
    assert result.status == "multi_closure"
    assert result.remaining_state_count == 3
    # Fixing x=1 determines y=1 uniquely under the equality constraint.
    fixed = medium.close(boundary={"x": 1})
    assert fixed.status == "unique_closure"
    assert fixed.states == ({"x": 1, "y": 1},)


def test_soc_monotonic_revelation_and_unique_collapse():
    solver = SOCRevelation(range(16))
    solver.reveal(lambda x: x % 2 == 0)
    result = solver.reveal(lambda x: x % 4 == 2)
    assert result.status == "partial_collapse"
    result = solver.reveal(lambda x: x == 10)
    assert result.status == "unique_collapse"
    assert result.entropy_bits == 0
    assert solver.reveal(lambda x: x == 11).status == "conflict"


def test_soc_affine_modular_general_gcd():
    assert recover_affine_mod(1, 5, 4, 14, 16) == [(3, 2)]
    assert recover_affine_mod(0, 0, 2, 1, 8) == []


def test_soc_gf2_basis_witness_recovery():
    columns = (0b001, 0b110, 0b101)
    bias = 0b011
    witnesses = [(0, bias)] + [(1 << i, columns[i] ^ bias) for i in range(3)]
    recovered, recovered_bias = recover_affine_gf2(witnesses, 3)
    assert recovered == columns
    assert recovered_bias == bias
    for x in range(8):
        assert apply_affine_gf2(x, recovered, recovered_bias) == apply_affine_gf2(x, columns, bias)


def test_v6_projection_reduces_global_divergence():
    torch.manual_seed(7)
    field = torch.randn(2, 16, 16, dtype=torch.float64)
    projected, phi, residual = macroscopic_projection(field)
    before = torch.linalg.vector_norm(divergence(field))
    after = torch.linalg.vector_norm(residual)
    assert torch.isfinite(phi).all()
    assert after < before * 1e-8


def test_l52_universal_set_selector_and_certificate():
    intents = [
        Intent("A", frozenset({"CARD", "COST"}), ("E1",), "T1", {"answer": "card"}),
        Intent("B", frozenset({"CARD", "TIME"}), ("E2",), "T2", {"answer": "delivery"}),
    ]
    selection = select_intent(["CARD", "COST"], intents)
    assert selection["intent"].intent_id == "A"
    cert = canonical_certificate(selection, {"passed": True})
    assert len(cert["sha256"]) == 64
    assert render_template("Result: {answer}", selection["intent"].canonical_state) == "Result: card"
