"""Finite-domain CON / ConDelta reference engine.

A CON medium is a set of shared variables, boundary assignments, and
simultaneously active relation constraints. Closure is computed as the exact
intersection of admissible assignments, not by token-frequency filtering.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ConDelta:
    name: str
    scope: tuple[str, ...]
    admissible: frozenset[tuple[int, ...]]

    def accepts(self, assignment: Mapping[str, int]) -> bool:
        return tuple(assignment[v] for v in self.scope) in self.admissible

    @classmethod
    def from_predicate(cls, name: str, scope: Sequence[str],
                       domains: Mapping[str, Iterable[int]],
                       predicate: Callable[..., bool]) -> "ConDelta":
        scope = tuple(scope)
        tuples = frozenset(
            values for values in product(*(tuple(domains[v]) for v in scope))
            if predicate(*values)
        )
        return cls(name=name, scope=scope, admissible=tuples)


@dataclass
class ClosureResult:
    status: str
    states: tuple[dict[str, int], ...]
    initial_state_count: int
    remaining_state_count: int
    remaining_dof_bits: float
    query_values: tuple[tuple[int, ...], ...] | None = None


class ConMedium:
    def __init__(self, domains: Mapping[str, Iterable[int]],
                 constraints: Sequence[ConDelta] = ()):
        self.domains = {name: tuple(sorted(set(values))) for name, values in domains.items()}
        if any(not values for values in self.domains.values()):
            raise ValueError("Every CON variable must have a non-empty domain.")
        self.constraints = list(constraints)
        for constraint in self.constraints:
            unknown = set(constraint.scope) - set(self.domains)
            if unknown:
                raise ValueError(f"Constraint {constraint.name} uses unknown variables: {unknown}")

    def add(self, constraint: ConDelta) -> None:
        unknown = set(constraint.scope) - set(self.domains)
        if unknown:
            raise ValueError(f"Constraint {constraint.name} uses unknown variables: {unknown}")
        self.constraints.append(constraint)

    def close(self, boundary: Mapping[str, int] | None = None,
              query: Sequence[str] | None = None,
              max_states: int = 2_000_000) -> ClosureResult:
        """Return exact Ω(M|B); query projects Ω without requiring global uniqueness."""
        boundary = dict(boundary or {})
        unknown = set(boundary) - set(self.domains)
        if unknown:
            raise ValueError(f"Boundary fixes unknown variables: {unknown}")
        for key, value in boundary.items():
            if value not in self.domains[key]:
                raise ValueError(f"Boundary value {value} is outside domain of {key}")

        variables = tuple(self.domains)
        active_domains = {
            key: ((boundary[key],) if key in boundary else self.domains[key])
            for key in variables
        }
        initial_count = 1
        for values in active_domains.values():
            initial_count *= len(values)
        if initial_count > max_states:
            raise ValueError(f"Exact closure would enumerate {initial_count:,} states; limit is {max_states:,}")

        states = []
        for values in product(*(active_domains[key] for key in variables)):
            assignment = dict(zip(variables, values))
            if all(constraint.accepts(assignment) for constraint in self.constraints):
                states.append(assignment)

        count = len(states)
        if count == 0:
            status = "conflict"
        elif count == 1:
            status = "unique_closure"
        elif count == initial_count:
            status = "no_effective_determination"
        else:
            status = "multi_closure"

        query_values = None
        if query is not None:
            query = tuple(query)
            if set(query) - set(variables):
                raise ValueError("Query contains unknown variables.")
            query_values = tuple(sorted({tuple(state[v] for v in query) for state in states}))

        import math
        dof_bits = math.log2(count) if count else float("-inf")
        return ClosureResult(status, tuple(states), initial_count, count, dof_bits, query_values)


def linear_relation(name: str, u: str, v: str, w: str,
                    domains: Mapping[str, Iterable[int]],
                    a: int = 1, b: int = 1, c: int = -1, d: int = 0, e: int = 0) -> ConDelta:
    """Programmable ConDelta F=a*u+b*v+c*w+d*u*v+e=0."""
    return ConDelta.from_predicate(
        name, (u, v, w), domains,
        lambda x, y, z: a*x + b*y + c*z + d*x*y + e == 0,
    )
