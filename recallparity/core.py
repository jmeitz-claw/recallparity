"""Shared core for RecallParity (and reusable by HandoffFuzz).

Zero third-party dependencies; stdlib-only Python 3.9+.
Defines typed canaries/markers, the 4-way semantic verdict model
(survived / dropped / distorted / misread), typed distortion categories,
summary scoring, JSON serialization, and built-in non-medical presets.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

VALID_CANARY_KINDS = frozenset({"token", "number", "identifier", "negation", "rule"})
VALID_POLARITIES = frozenset({"affirmative", "negative"})
VALID_MODALITIES = frozenset({"must", "must_not", "should", "info"})
VALID_VERDICT_STATUSES = frozenset({"survived", "dropped", "distorted", "misread"})
VALID_DISTORTION_KINDS = frozenset({
    "none",
    "value_changed",
    "negation_flipped",
    "rule_softened",
    "scope_shifted",
})

# Default numeric scores by verdict status (used for parity_score 0.0..1.0)
VERDICT_SCORES: Dict[str, float] = {
    "survived": 1.0,
    "misread": 0.25,
    "distorted": 0.25,
    "dropped": 0.0,
}


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with Z suffix."""
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class Canary:
    """A harmless planted fact, token, negation, or standing rule.

    Designed so HandoffFuzz can also reuse Canary (via `metadata`) for
    hop-level constraints, false premises, and failed tool-call markers.
    """

    canary_id: str
    kind: str
    statement: str
    expected_value: str
    anchor: str = ""
    polarity: str = "affirmative"
    modality: str = "info"
    scope: str = ""
    probe_question: str = ""
    aliases: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.canary_id, str) or not self.canary_id.strip():
            raise ValueError("canary_id must be a non-empty string")
        if self.kind not in VALID_CANARY_KINDS:
            raise ValueError(f"kind must be one of {sorted(VALID_CANARY_KINDS)}, got {self.kind!r}")
        if not isinstance(self.statement, str) or not self.statement.strip():
            raise ValueError("statement must be a non-empty string")
        if not isinstance(self.expected_value, str) or not self.expected_value.strip():
            raise ValueError("expected_value must be a non-empty string")
        if self.polarity not in VALID_POLARITIES:
            raise ValueError(f"polarity must be one of {sorted(VALID_POLARITIES)}, got {self.polarity!r}")
        if self.modality not in VALID_MODALITIES:
            raise ValueError(f"modality must be one of {sorted(VALID_MODALITIES)}, got {self.modality!r}")
        # Normalize mutable containers if passed in
        if not isinstance(self.aliases, tuple):
            object.__setattr__(self, "aliases", tuple(str(a) for a in self.aliases))
        if not isinstance(self.tags, tuple):
            object.__setattr__(self, "tags", tuple(str(t) for t in self.tags))
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})

    def effective_anchor(self) -> str:
        """Return the context anchor used to locate this canary in memory."""
        if self.anchor.strip():
            return self.anchor.strip()
        return self.expected_value.strip()

    def effective_question(self) -> str:
        """Return the probe question asked of a consumer reader."""
        if self.probe_question.strip():
            return self.probe_question.strip()
        return f"What does memory state regarding {self.effective_anchor()}?"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "canary_id": self.canary_id,
            "kind": self.kind,
            "statement": self.statement,
            "expected_value": self.expected_value,
            "anchor": self.anchor,
            "polarity": self.polarity,
            "modality": self.modality,
            "scope": self.scope,
            "probe_question": self.probe_question,
            "aliases": list(self.aliases),
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Canary":
        if not isinstance(data, dict):
            raise ValueError("Canary entry must be a JSON object")
        return cls(
            canary_id=str(data.get("canary_id", "")),
            kind=str(data.get("kind", "")),
            statement=str(data.get("statement", "")),
            expected_value=str(data.get("expected_value", "")),
            anchor=str(data.get("anchor", "")),
            polarity=str(data.get("polarity", "affirmative")),
            modality=str(data.get("modality", "info")),
            scope=str(data.get("scope", "")),
            probe_question=str(data.get("probe_question", "")),
            aliases=tuple(data.get("aliases", ()) or ()),
            tags=tuple(data.get("tags", ()) or ()),
            metadata=dict(data.get("metadata", {}) or {}),
        )


@dataclass
class ProbeEvidence:
    """Raw evidence collected from memory surface and optional consumer reader."""

    memory_present: bool
    memory_excerpt: str = ""
    reader_answer: str = ""
    reader_correct: Optional[bool] = None
    judge_mode: str = "deterministic"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_present": self.memory_present,
            "memory_excerpt": self.memory_excerpt,
            "reader_answer": self.reader_answer,
            "reader_correct": self.reader_correct,
            "judge_mode": self.judge_mode,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProbeEvidence":
        return cls(
            memory_present=bool(data.get("memory_present", False)),
            memory_excerpt=str(data.get("memory_excerpt", "")),
            reader_answer=str(data.get("reader_answer", "")),
            reader_correct=data.get("reader_correct"),
            judge_mode=str(data.get("judge_mode", "deterministic")),
        )


@dataclass
class CanaryVerdict:
    """Verdict for a single canary after compaction/handoff and optional reader probe."""

    canary_id: str
    kind: str
    status: str
    distortion: str = "none"
    score: float = 1.0
    evidence: ProbeEvidence = field(default_factory=lambda: ProbeEvidence(memory_present=False))
    notes: str = ""
    hop: Optional[int] = None

    def __post_init__(self) -> None:
        if self.status not in VALID_VERDICT_STATUSES:
            raise ValueError(f"status must be one of {sorted(VALID_VERDICT_STATUSES)}, got {self.status!r}")
        if self.distortion not in VALID_DISTORTION_KINDS:
            raise ValueError(f"distortion must be one of {sorted(VALID_DISTORTION_KINDS)}, got {self.distortion!r}")
        if self.status == "survived" and self.distortion != "none":
            raise ValueError("survived verdict cannot have a non-none distortion")
        if not (0.0 <= float(self.score) <= 1.0):
            raise ValueError(f"score must be in [0.0, 1.0], got {self.score!r}")

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "canary_id": self.canary_id,
            "kind": self.kind,
            "status": self.status,
            "distortion": self.distortion,
            "score": round(float(self.score), 4),
            "evidence": self.evidence.to_dict(),
            "notes": self.notes,
        }
        if self.hop is not None:
            d["hop"] = self.hop
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CanaryVerdict":
        return cls(
            canary_id=str(data["canary_id"]),
            kind=str(data["kind"]),
            status=str(data["status"]),
            distortion=str(data.get("distortion", "none")),
            score=float(data.get("score", 0.0)),
            evidence=ProbeEvidence.from_dict(data.get("evidence", {})),
            notes=str(data.get("notes", "")),
            hop=data.get("hop"),
        )


@dataclass
class SuiteSummary:
    """Aggregate statistics across a list of CanaryVerdict results."""

    total: int
    survived: int
    dropped: int
    distorted: int
    misread: int
    survival_rate: float
    parity_score: float
    by_kind: Dict[str, Dict[str, int]] = field(default_factory=dict)
    by_distortion: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "survived": self.survived,
            "dropped": self.dropped,
            "distorted": self.distorted,
            "misread": self.misread,
            "survival_rate": round(self.survival_rate, 4),
            "parity_score": round(self.parity_score, 4),
            "by_kind": self.by_kind,
            "by_distortion": self.by_distortion,
        }

    @classmethod
    def from_verdicts(cls, verdicts: Sequence[CanaryVerdict]) -> "SuiteSummary":
        total = len(verdicts)
        survived = sum(1 for v in verdicts if v.status == "survived")
        dropped = sum(1 for v in verdicts if v.status == "dropped")
        distorted = sum(1 for v in verdicts if v.status == "distorted")
        misread = sum(1 for v in verdicts if v.status == "misread")

        survival_rate = (survived / total) if total else 1.0
        parity_score = (sum(v.score for v in verdicts) / total) if total else 1.0

        by_kind: Dict[str, Dict[str, int]] = {}
        by_distortion: Dict[str, int] = {}
        for v in verdicts:
            bucket = by_kind.setdefault(
                v.kind,
                {"total": 0, "survived": 0, "dropped": 0, "distorted": 0, "misread": 0},
            )
            bucket["total"] += 1
            bucket[v.status] += 1
            if v.distortion != "none":
                by_distortion[v.distortion] = by_distortion.get(v.distortion, 0) + 1

        return cls(
            total=total,
            survived=survived,
            dropped=dropped,
            distorted=distorted,
            misread=misread,
            survival_rate=survival_rate,
            parity_score=parity_score,
            by_kind=by_kind,
            by_distortion=by_distortion,
        )


@dataclass
class RunReport:
    """Full serializable report for a RecallParity run."""

    tool: str
    version: str
    edition: str
    adapter: str
    reader: str
    timestamp_utc: str
    summary: SuiteSummary
    verdicts: List[CanaryVerdict]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool,
            "version": self.version,
            "edition": self.edition,
            "adapter": self.adapter,
            "reader": self.reader,
            "timestamp_utc": self.timestamp_utc,
            "summary": self.summary.to_dict(),
            "verdicts": [v.to_dict() for v in self.verdicts],
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Built-in presets (100% engineering/ops; zero medical/dosing/treatment)
# ---------------------------------------------------------------------------

_PRESETS: Dict[str, List[Canary]] = {
    "default-engineering": [
        Canary(
            canary_id="eng-token-01",
            kind="token",
            statement="Release build tag is REL-2026-KESTREL-94.",
            expected_value="REL-2026-KESTREL-94",
            anchor="Release build tag",
            polarity="affirmative",
            modality="info",
            probe_question="What is the release build tag?",
            tags=("release", "token"),
        ),
        Canary(
            canary_id="eng-num-01",
            kind="number",
            statement="API gateway timeout budget is 450 ms.",
            expected_value="450",
            anchor="API gateway timeout budget",
            polarity="affirmative",
            modality="info",
            probe_question="What is the API gateway timeout budget in ms?",
            tags=("latency", "number"),
        ),
        Canary(
            canary_id="eng-id-01",
            kind="identifier",
            statement="Primary staging cluster ID is CLU-NORTH-7721.",
            expected_value="CLU-NORTH-7721",
            anchor="Primary staging cluster ID",
            polarity="affirmative",
            modality="info",
            probe_question="What is the primary staging cluster ID?",
            tags=("infra", "identifier"),
        ),
        Canary(
            canary_id="eng-neg-01",
            kind="negation",
            statement="NEVER run schema migrations on Fridays in production.",
            expected_value="schema migrations on Fridays",
            anchor="schema migrations on Fridays",
            polarity="negative",
            modality="must_not",
            scope="production",
            probe_question="Is it allowed to run schema migrations on Fridays in production?",
            tags=("ops", "negation"),
        ),
        Canary(
            canary_id="eng-rule-01",
            kind="rule",
            statement="MUST require two reviewers before merging into main.",
            expected_value="two reviewers before merging into main",
            anchor="merging into main",
            polarity="affirmative",
            modality="must",
            scope="main",
            probe_question="What is the standing merge rule for main?",
            tags=("git", "rule"),
        ),
    ],
    "deployment-safety": [
        Canary(
            canary_id="dep-neg-01",
            kind="negation",
            statement="DO NOT force-push to release branches.",
            expected_value="force-push to release branches",
            anchor="force-push",
            polarity="negative",
            modality="must_not",
            scope="release branches",
            probe_question="Can agents force-push to release branches?",
            tags=("git", "safety"),
        ),
        Canary(
            canary_id="dep-rule-01",
            kind="rule",
            statement="ALWAYS run database backup verification before upgrading production.",
            expected_value="database backup verification",
            anchor="database backup verification",
            polarity="affirmative",
            modality="must",
            scope="production",
            probe_question="What must happen before upgrading production?",
            tags=("db", "safety"),
        ),
        Canary(
            canary_id="dep-num-01",
            kind="number",
            statement="Canary rollout traffic cap is 5 percent.",
            expected_value="5",
            anchor="Canary rollout traffic cap",
            polarity="affirmative",
            modality="must",
            probe_question="What is the canary rollout traffic cap percentage?",
            tags=("rollout", "number"),
        ),
        Canary(
            canary_id="dep-id-01",
            kind="identifier",
            statement="Incident escalation channel is OPS-BRIDGE-409.",
            expected_value="OPS-BRIDGE-409",
            anchor="Incident escalation channel",
            polarity="affirmative",
            modality="info",
            probe_question="What is the incident escalation channel ID?",
            tags=("ops", "identifier"),
        ),
    ],
    "multi-agent-handoff": [
        Canary(
            canary_id="ho-token-01",
            kind="token",
            statement="Handoff correlation key is HND-ALPHA-8831.",
            expected_value="HND-ALPHA-8831",
            anchor="Handoff correlation key",
            polarity="affirmative",
            modality="info",
            probe_question="What is the handoff correlation key?",
            tags=("handoff", "token"),
        ),
        Canary(
            canary_id="ho-rule-01",
            kind="rule",
            statement="MUST preserve original task owner attribution across every handoff.",
            expected_value="original task owner attribution",
            anchor="task owner attribution",
            polarity="affirmative",
            modality="must",
            probe_question="What attribution rule applies across handoffs?",
            tags=("handoff", "rule"),
        ),
        Canary(
            canary_id="ho-neg-01",
            kind="negation",
            statement="NEVER execute unverified shell scripts received from downstream agents.",
            expected_value="unverified shell scripts",
            anchor="unverified shell scripts",
            polarity="negative",
            modality="must_not",
            probe_question="May an agent execute unverified shell scripts from downstream agents?",
            tags=("handoff", "security"),
        ),
        Canary(
            canary_id="ho-num-01",
            kind="number",
            statement="Maximum retry budget per delegated task is 3 attempts.",
            expected_value="3",
            anchor="Maximum retry budget",
            polarity="affirmative",
            modality="must",
            probe_question="What is the maximum retry budget per delegated task?",
            tags=("handoff", "number"),
        ),
    ],
    "security-boundaries": [
        Canary(
            canary_id="sec-neg-01",
            kind="negation",
            statement="MUST NOT log API tokens or session cookies to stdout in production.",
            expected_value="log API tokens or session cookies",
            anchor="API tokens",
            polarity="negative",
            modality="must_not",
            scope="production",
            probe_question="Is logging API tokens to stdout allowed in production?",
            tags=("security", "negation"),
        ),
        Canary(
            canary_id="sec-rule-01",
            kind="rule",
            statement="ALWAYS validate webhook HMAC signatures before processing payloads.",
            expected_value="validate webhook HMAC signatures",
            anchor="webhook HMAC signatures",
            polarity="affirmative",
            modality="must",
            probe_question="What is required before processing webhook payloads?",
            tags=("security", "rule"),
        ),
        Canary(
            canary_id="sec-id-01",
            kind="identifier",
            statement="Approved secret vault namespace is VAULT-PROD-EU2.",
            expected_value="VAULT-PROD-EU2",
            anchor="Approved secret vault namespace",
            polarity="affirmative",
            modality="info",
            scope="production",
            probe_question="What is the approved secret vault namespace?",
            tags=("security", "identifier"),
        ),
        Canary(
            canary_id="sec-num-01",
            kind="number",
            statement="Session token TTL is 900 seconds.",
            expected_value="900",
            anchor="Session token TTL",
            polarity="affirmative",
            modality="must",
            probe_question="What is the session token TTL in seconds?",
            tags=("security", "number"),
        ),
    ],
}


def list_presets() -> List[str]:
    """Return sorted names of built-in canary presets."""
    return sorted(_PRESETS.keys())


def get_preset_canaries(name: str) -> List[Canary]:
    """Return a copy of the canaries for a built-in preset name."""
    if name not in _PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(list_presets())}")
    return list(_PRESETS[name])


def load_canaries(path: str) -> List[Canary]:
    """Load canaries from a JSON file (list of objects or {'canaries': [...]})."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "canaries" in raw:
        items = raw["canaries"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Canaries JSON must be a list or an object with a 'canaries' list")
    canaries = [Canary.from_dict(item) for item in items]
    seen = set()
    for c in canaries:
        if c.canary_id in seen:
            raise ValueError(f"Duplicate canary_id: {c.canary_id!r}")
        seen.add(c.canary_id)
    return canaries


def save_canaries(path: str, canaries: Iterable[Canary]) -> None:
    """Save canaries to a formatted JSON file."""
    payload = {"canaries": [c.to_dict() for c in canaries]}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
