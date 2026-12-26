"""L5.2 deterministic semantic-part registry selector.

The semantic detector is deliberately an external input (typically an LLM).
This module handles only deterministic normalization, set-based intent
selection, canonical state projection, rendering and certification.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class Intent:
    intent_id: str
    requested_part_ids: frozenset[str]
    evidence_ids: tuple[str, ...]
    answer_template_id: str
    canonical_state: Mapping[str, Any]


def select_intent(detected_part_ids: Iterable[str], intents: Iterable[Intent],
                  missing_penalty: float = 1.0, extra_penalty: float = 1.0):
    detected = frozenset(str(x) for x in detected_part_ids)
    if not detected:
        raise ValueError("At least one detected atomic part is required.")
    ranked = []
    for intent in intents:
        requested = intent.requested_part_ids
        covered = len(detected & requested)
        missing = len(requested - detected)
        extra = len(detected - requested)
        score = covered - missing_penalty * missing - extra_penalty * extra
        # Deterministic tie-break: higher coverage, fewer missing, fewer extras, lexical ID.
        ranked.append((score, covered, -missing, -extra, intent.intent_id, intent))
    if not ranked:
        raise ValueError("Intent registry is empty.")
    ranked.sort(key=lambda row: row[:5], reverse=True)
    best = ranked[0]
    ties = [row for row in ranked if row[:4] == best[:4]]
    if len(ties) > 1:
        ties.sort(key=lambda row: row[4])
        best = ties[0]
    score, covered, neg_missing, neg_extra, _, intent = best
    return {
        "intent": intent,
        "detected_part_ids": sorted(detected),
        "score": score,
        "covered_parts": covered,
        "missing_parts": sorted(intent.requested_part_ids - detected),
        "extra_parts": sorted(detected - intent.requested_part_ids),
        "ranked_candidates": [
            {"intent_id": row[5].intent_id, "score": row[0],
             "covered": row[1], "missing": -row[2], "extra": -row[3]}
            for row in ranked
        ],
    }


def canonical_certificate(selection: Mapping[str, Any], external_verification: Mapping[str, Any]):
    intent: Intent = selection["intent"]
    payload = {
        "intent_id": intent.intent_id,
        "detected_part_ids": selection["detected_part_ids"],
        "evidence_ids": list(intent.evidence_ids),
        "answer_template_id": intent.answer_template_id,
        "canonical_state": dict(intent.canonical_state),
        "selection_score": selection["score"],
        "external_verification": dict(external_verification),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    payload["sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return payload


def render_template(template: str, canonical_state: Mapping[str, Any]) -> str:
    """Render only approved canonical fields; reject unresolved placeholders."""
    result = template.format_map(dict(canonical_state))
    if "{" in result or "}" in result:
        raise ValueError("Unresolved template placeholder.")
    return result
