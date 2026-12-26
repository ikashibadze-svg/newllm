"""SOC Constraint Revelation reference implementation.

The candidate solution set is reduced only by intersection with independently
supplied witnesses/constraints. No candidate is invented by the solver.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd, log2
from typing import Callable, Generic, Hashable, Iterable, TypeVar

T = TypeVar("T", bound=Hashable)


@dataclass(frozen=True)
class SOCResult(Generic[T]):
    candidates: frozenset[T]
    initial_count: int
    witness_counts: tuple[int, ...]
    @property
    def count(self) -> int:
        return len(self.candidates)
    @property
    def entropy_bits(self) -> float:
        return log2(self.count) if self.count else float("-inf")
    @property
    def status(self) -> str:
        if self.count == 0:
            return "conflict"
        if self.count == 1:
            return "unique_collapse"
        if self.count == self.initial_count:
            return "no_reduction"
        return "partial_collapse"


class SOCRevelation(Generic[T]):
    def __init__(self, candidate_space: Iterable[T]):
        self.initial = frozenset(candidate_space)
        if not self.initial:
            raise ValueError("Initial candidate space must be non-empty.")
        self.current = self.initial
        self.witness_counts: list[int] = []

    def reveal(self, witness: Callable[[T], bool]) -> SOCResult[T]:
        before = len(self.current)
        self.current = frozenset(candidate for candidate in self.current if witness(candidate))
        if len(self.current) > before:
            raise AssertionError("SOC monotonicity violated.")
        self.witness_counts.append(len(self.current))
        return self.result()

    def result(self) -> SOCResult[T]:
        return SOCResult(self.current, len(self.initial), tuple(self.witness_counts))


def recover_affine_mod(x1: int, y1: int, x2: int, y2: int, modulus: int):
    """Solve y=a*x+b (mod M), returning all a,b solutions or conflict.

    For d*x*a = d*y (mod M), let g=gcd(d*x,M). If g does not divide d*y,
    there are no solutions. Otherwise there are g residue classes for a;
    b is determined for each a.
    """
    if modulus <= 1:
        raise ValueError("modulus must exceed 1")
    dx, dy = (x2 - x1) % modulus, (y2 - y1) % modulus
    g = gcd(dx, modulus)
    if dy % g:
        return []
    reduced_mod = modulus // g
    if reduced_mod == 1:
        a0 = 0
    else:
        a0 = ((dy // g) * pow(dx // g, -1, reduced_mod)) % reduced_mod
    solutions = []
    for j in range(g):
        a = a0 + j * reduced_mod
        b = (y1 - a * x1) % modulus
        solutions.append((a % modulus, b))
    return solutions


def recover_affine_gf2(witnesses: Iterable[tuple[int, int]], nbits: int):
    """Recover y=A*x XOR b from x=0 and basis-vector witnesses.

    Returns the unique (column tuple, bias) when all nbits+1 witnesses exist.
    """
    if nbits <= 0:
        raise ValueError("nbits must be positive")
    mask = (1 << nbits) - 1
    observed = {}
    for x, y in witnesses:
        if x & ~mask or y & ~mask:
            raise ValueError("Witness exceeds declared bit width.")
        if x in observed and observed[x] != y:
            raise ValueError("Conflicting witnesses for the same input.")
        observed[x] = y
    if 0 not in observed:
        raise ValueError("Missing zero-input witness.")
    bias = observed[0]
    columns = []
    for bit in range(nbits):
        basis = 1 << bit
        if basis not in observed:
            raise ValueError(f"Missing basis witness for bit {bit}.")
        columns.append(observed[basis] ^ bias)
    return tuple(columns), bias


def apply_affine_gf2(x: int, columns: tuple[int, ...], bias: int) -> int:
    y = bias
    bit = 0
    while x:
        if x & 1:
            y ^= columns[bit]
        x >>= 1
        bit += 1
    return y
