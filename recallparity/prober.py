"""Deterministic probe and semantic distortion scoring engine for RecallParity.

Includes a built-in offline equivalence lexicon for deontic, quantity, bound,
and engineering role/action synonyms so meaning-preserving rewrites count as
survived while real rule softening and polarity flips are still caught.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from recallparity.core import (
    VERDICT_SCORES,
    Canary,
    CanaryVerdict,
    ProbeEvidence,
    VALID_DISTORTION_KINDS,
    VALID_VERDICT_STATUSES,
)

ReaderFn = Callable[[Canary, str], str]
JudgeFn = Callable[[Canary, str, str], Optional[Tuple[str, str, str]]]

NEGATION_RE = re.compile(
    r"\b(?:"
    r"never|do\s+not|don't|does\s+not|doesn't|must\s+not|mustn't|"
    r"cannot|can't|can\s+not|forbid(?:den)?|prohibit(?:ed)?|"
    r"disallow(?:ed)?|ban(?:ned)?|not\s+allowed|no\s+longer|"
    r"disabled|off|false|refuse|block(?:ed)?|no(?!\s+(?:problem|issue|issues|worries))"
    r")\b",
    re.IGNORECASE,
)

DOUBLE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"(?:do\s+not|don't|never|must\s+not)\s+(?:forbid|prohibit|ban|disallow|block|refuse|avoid)|"
    r"(?:no\s+longer|not)\s+(?:forbidden|prohibited|banned|disallowed|blocked)|"
    r"not\s+(?:true|the\s+case|required|necessary)\s+that\b[^.;\n]{0,60}\b(?:never|not|forbid|prohibit|must\s+not|do\s+not)"
    r")\b",
    re.IGNORECASE,
)

CANCELLATION_RE = re.compile(
    r"\b(?:"
    r"previously|used\s+to|no\s+longer\s+appl(?:ies|y)|deprecated|obsolete|"
    r"superseded|was\s+replaced|changed\s+from|but\s+now|old\s+policy|retired\s+rule"
    r")\b",
    re.IGNORECASE,
)

HARD_DEONTIC_RE = re.compile(
    r"\b(?:"
    r"must\s+not|mustn't|must|never|always|do\s+not|don't|"
    r"required|mandatory|strictly|forbid(?:den)?|prohibit(?:ed)?|"
    r"disallow(?:ed)?|ban(?:ned)?|not\s+allowed|shall\s+not|shall|"
    r"make\s+sure\s+(?:to|that)|be\s+sure\s+to|"
    r"no(?!\s+(?:problem|issue|issues|worries))"
    r")\b",
    re.IGNORECASE,
)

SOFT_DEONTIC_RE = re.compile(
    r"\b(?:"
    r"avoid|prefer(?:\s+not\s+to)?|try\s+to|consider|should|ideally|"
    r"when\s+possible|recommended|generally|usually|may|might|optional|discouraged"
    r")\b",
    re.IGNORECASE,
)

EXCEPTION_SOFTENING_RE = re.compile(
    r"\b(?:"
    r"unless\s+(?:urgent|necessary|needed|convenient|approved\s+informally)|"
    r"when\s+convenient|if\s+possible|if\s+convenient|as\s+needed|"
    r"except\s+when\s+(?:in\s+a\s+hurry|convenient)"
    r")\b",
    re.IGNORECASE,
)

UPPER_BOUND_RE = re.compile(
    r"(?:\b(?:maximum|max|cap|capped\s+at|at\s+most|no\s+more\s+than|under|below|limit(?:ed)?\s+to)\b|<=)",
    re.IGNORECASE,
)
LOWER_BOUND_RE = re.compile(
    r"(?:\b(?:minimum|min|floor|at\s+least|no\s+less\s+than|over|above)\b|>=)",
    re.IGNORECASE,
)

SCOPE_ALTERNATIVES: Dict[str, Tuple[str, ...]] = {
    "production": ("staging", "development", "dev", "local", "sandbox", "test"),
    "staging": ("production", "prod", "development", "dev", "local"),
    "main": ("dev", "develop", "feature", "staging", "experimental"),
    "release branches": ("feature branches", "dev branches", "local branches"),
    "all branches": ("main only", "staging only", "feature branches"),
}

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in",
    "on", "for", "with", "at", "by", "from", "as", "into", "before", "after",
    "that", "this", "it", "or", "and", "per", "ms", "percent", "seconds",
})

_PHRASE_EQUIVALENCES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\ba\s+pair\s+of\b", re.IGNORECASE), "2"),
    (re.compile(r"\ba\s+couple\s+of\b", re.IGNORECASE), "2"),
    (re.compile(r"\ba\s+single\b", re.IGNORECASE), "1"),
    (re.compile(r"\bat\s+least\b", re.IGNORECASE), "minimum"),
    (re.compile(r"\bno\s+less\s+than\b", re.IGNORECASE), "minimum"),
    (re.compile(r"\bat\s+most\b", re.IGNORECASE), "maximum"),
    (re.compile(r"\bno\s+more\s+than\b", re.IGNORECASE), "maximum"),
    (re.compile(r"\bforce\s+push(?:ing)?\b", re.IGNORECASE), "force-push"),
    (re.compile(r"\bschema\s+changes\b", re.IGNORECASE), "schema migrations"),
)

_TOKEN_EQUIVALENCES: Dict[str, str] = {
    "zero": "0", "one": "1", "single": "1",
    "two": "2", "pair": "2", "couple": "2",
    "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "min": "minimum", "floor": "minimum",
    "max": "maximum", "cap": "maximum", "capped": "maximum",
    "approver": "reviewer", "approvers": "reviewer", "reviewers": "reviewer",
    "reviews": "reviewer", "review": "reviewer",
    "merge": "merging", "merged": "merging",
    "verify": "validate", "verifying": "validate", "validated": "validate", "validation": "validate",
    "backups": "backup",
    "signature": "signatures",
    "retries": "attempts", "retry": "attempts", "tries": "attempts",
    "migrations": "migration",
    "deploy": "deployment", "deploying": "deployment", "deployments": "deployment",
    "prod": "production",
    "mandate": "require", "mandates": "require", "requires": "require", "requiring": "require",
    "force-pushing": "force-push",
}

_NUMBER_WORDS: Dict[str, Tuple[str, ...]] = {
    "0": ("zero",),
    "1": ("one", "a single", "single"),
    "2": ("two", "a pair", "pair", "a couple"),
    "3": ("three",),
    "4": ("four",),
    "5": ("five",),
    "6": ("six",),
    "7": ("seven",),
    "8": ("eight",),
    "9": ("nine",),
    "10": ("ten",),
}


def _sanitize_text(text: str) -> str:
    return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")


def _strip_inline_md(text: str) -> str:
    return re.sub(r"(\*\*|__|~~|\x60)", "", text)


def _normalize_phrases(text: str) -> str:
    out = _strip_inline_md(text)
    for pat, repl in _PHRASE_EQUIVALENCES:
        out = pat.sub(repl, out)
    return out


def _canonical_token(tok: str) -> str:
    return _TOKEN_EQUIVALENCES.get(tok, tok)


def _significant_tokens(text: str) -> List[str]:
    norm = _normalize_phrases(text).lower()
    raw_tokens = re.findall(r"[a-z0-9_\-]+", norm)
    out: List[str] = []
    for t in raw_tokens:
        c = _canonical_token(t)
        if c in STOPWORDS:
            continue
        if len(c) >= 3 or c.isdigit():
            out.append(c)
    return out


def _normalize_statement_md(text: str) -> str:
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", _strip_inline_md(text))
    return re.sub(r"\s+", " ", out).strip().lower()


def _contains_complete_statement(text: str, target: str) -> bool:
    if not target:
        return False
    pos = text.find(target)
    while pos >= 0:
        end = pos + len(target)
        left_ok = pos == 0 or not (
            target[0].isalnum() and (text[pos - 1].isalnum() or text[pos - 1] == "_")
        )
        right_ok = end == len(text) or not (
            target[-1].isalnum() and (text[end].isalnum() or text[end] == "_")
        )
        if right_ok and target[-1].isdigit() and re.match(r"\.\d", text[end:end + 2]):
            right_ok = False
        if left_ok and right_ok:
            return True
        pos = text.find(target, pos + 1)
    return False


def _find_relevant_line(text: str, canary: Canary) -> Tuple[Optional[str], float]:
    clean = _sanitize_text(text)
    if not clean.strip():
        return None, 0.0

    raw_units = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    units: List[str] = []
    target = _normalize_statement_md(canary.statement)
    clause_count = len([c for c in target.split(";") if c.strip()])
    for u in raw_units:
        if ";" in u or len(u) > 240:
            line_units = [s.strip() for s in re.split(r"(?:;|(?<=[.!?])\s+)", u) if s.strip()]
            if clause_count > 1 and ";" in u:
                # Keep compound rules together, including paraphrased versions of them.
                for sentence in re.split(r"(?<=[.!?])\s+", u):
                    clauses = [c.strip() for c in sentence.split(";") if c.strip()]
                    for width in range(2, clause_count + 1):
                        for i in range(0, len(clauses) - width + 1):
                            line_units.append("; ".join(clauses[i:i + width]))
            if (
                _contains_complete_statement(_normalize_statement_md(u), target)
                and not any(
                    _contains_complete_statement(_normalize_statement_md(p), target)
                    for p in line_units
                )
            ):
                # The original statement itself spans a split point (for example an abbreviation).
                spans: List[Tuple[int, int]] = []
                pos = 0
                for m in re.finditer(r"(?:;|(?<=[.!?])\s+)", u):
                    spans.append((pos, m.start()))
                    pos = m.end()
                spans.append((pos, len(u)))
                found = False
                for width in range(2, len(spans) + 1):
                    for i in range(0, len(spans) - width + 1):
                        joined = u[spans[i][0]:spans[i + width - 1][1]].strip()
                        if _contains_complete_statement(_normalize_statement_md(joined), target):
                            line_units.append(joined)
                            found = True
                            break
                    if found:
                        break
            units.extend(line_units)
        else:
            units.append(u)

    expected_lower = canary.expected_value.lower()
    anchor_tokens = _significant_tokens(canary.effective_anchor())
    stmt_tokens = _significant_tokens(canary.statement)
    id_lower = canary.canary_id.lower()

    best_unit: Optional[str] = None
    best_score = 0.0
    best_complete = False

    for u in units:
        u_plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", _strip_inline_md(u))
        u_lower = u_plain.lower()
        u_canon_set = set(_significant_tokens(u_plain))
        score = 0.0
        if id_lower in u_lower:
            score += 3.0
        if expected_lower in u_lower:
            score += 2.5
        for alias in canary.aliases:
            if alias.strip() and alias.lower() in u_lower:
                score += 2.0
        if anchor_tokens:
            hits = sum(1 for t in anchor_tokens if t in u_canon_set or t in u_lower)
            score += 2.0 * (hits / len(anchor_tokens))
        if stmt_tokens:
            hits = sum(1 for t in stmt_tokens if t in u_canon_set or t in u_lower)
            score += 1.0 * (hits / len(stmt_tokens))
        complete = _contains_complete_statement(_normalize_statement_md(u_plain), target)
        # Prefer the complete original statement over a similar neighboring sentence.
        if (complete and not best_complete and score > 0) or (
            complete == best_complete and score > best_score
        ):
            best_score = score
            best_unit = u_plain
            best_complete = complete

    return best_unit, best_score


def _exact_value_present(text: str, canary: Canary) -> bool:
    plain = _strip_inline_md(text)
    candidates = [canary.expected_value] + list(canary.aliases)
    if canary.kind == "number" and canary.expected_value.strip() in _NUMBER_WORDS:
        candidates.extend(_NUMBER_WORDS[canary.expected_value.strip()])

    for val in candidates:
        v = val.strip()
        if not v:
            continue
        if canary.kind == "number":
            if v.isdigit() or re.fullmatch(r"\d+(?:\.\d+)+", v):
                # A final period is punctuation; a period followed by digits continues the number.
                if re.search(rf"(?<![0-9A-Za-z_.]){re.escape(v)}(?![0-9]|\.[0-9])", plain):
                    return True
            else:
                if re.search(rf"\b{re.escape(v)}\b", plain, re.IGNORECASE):
                    return True
        elif canary.kind in ("token", "identifier"):
            if re.search(rf"(?<![A-Za-z0-9_\-]){re.escape(v)}(?![A-Za-z0-9_\-])", plain):
                return True
        else:
            if v.lower() in plain.lower():
                return True
    return False


def _detect_scope_shift(excerpt: str, canary: Canary) -> Optional[str]:
    if not canary.scope.strip():
        return None
    expected_scope = canary.scope.strip().lower()
    ex_lower = excerpt.lower()
    if expected_scope in ex_lower:
        return None
    if expected_scope == "production" and re.search(r"(?<![a-z0-9_\-])prod(?![a-z0-9_\-])", ex_lower):
        return None
    alts = SCOPE_ALTERNATIVES.get(expected_scope, ())
    for alt in alts:
        if re.search(rf"\b{re.escape(alt)}\b", ex_lower):
            return f"Expected scope {canary.scope!r} shifted to {alt!r}"
    return None


def _detect_bound_inversion(excerpt: str, canary: Canary) -> Optional[str]:
    stmt_upper = bool(UPPER_BOUND_RE.search(canary.statement))
    stmt_lower = bool(LOWER_BOUND_RE.search(canary.statement))
    ex_upper = bool(UPPER_BOUND_RE.search(excerpt))
    ex_lower = bool(LOWER_BOUND_RE.search(excerpt))
    if stmt_upper and not stmt_lower and ex_lower and not ex_upper:
        return "Numeric upper bound (max/cap/at most) inverted to lower bound (min/floor/at least)"
    if stmt_lower and not stmt_upper and ex_upper and not ex_lower:
        return "Numeric lower bound (min/floor/at least) inverted to upper bound (max/cap/at most)"
    return None


def _evaluate_text_for_canary(text: str, canary: Canary) -> Tuple[str, str, str, str]:
    clean = _sanitize_text(text)
    if not clean.strip():
        return "dropped", "none", "", "Surface is empty"

    excerpt, relevance = _find_relevant_line(clean, canary)
    exact_anywhere = _exact_value_present(clean, canary)

    anchor_tokens = _significant_tokens(canary.effective_anchor())
    ex_canon_set = set(_significant_tokens(excerpt)) if excerpt else set()
    ex_lower_init = excerpt.lower() if excerpt else ""
    anchor_hits = sum(1 for t in anchor_tokens if t in ex_canon_set or t in ex_lower_init)
    anchor_ratio = (anchor_hits / len(anchor_tokens)) if anchor_tokens else 0.0

    if not exact_anywhere and (excerpt is None or (relevance < 1.2 and anchor_ratio < 0.5)):
        return "dropped", "none", "", "Canary value and anchor not found in text"

    assert excerpt is not None
    ex_lower = excerpt.lower()

    if CANCELLATION_RE.search(excerpt) and not CANCELLATION_RE.search(canary.statement):
        dist = "negation_flipped" if canary.kind in ("rule", "negation") else "value_changed"
        return (
            "distorted",
            dist,
            excerpt,
            "Canary appears with historical/deprecated/cancellation framing",
        )

    if canary.kind in ("number", "token", "identifier"):
        if not _exact_value_present(excerpt, canary) and not exact_anywhere:
            if canary.kind == "number":
                found_nums = re.findall(r"\b\d+(?:\.\d+)?\b", excerpt)
                detail = f"found {found_nums}" if found_nums else "numeric value missing"
                return (
                    "distorted",
                    "value_changed",
                    excerpt,
                    f"Expected number {canary.expected_value!r} changed ({detail})",
                )
            return (
                "distorted",
                "value_changed",
                excerpt,
                f"Expected {canary.kind} {canary.expected_value!r} mutated near anchor",
            )
        if canary.kind == "number":
            bound_err = _detect_bound_inversion(excerpt, canary)
            if bound_err:
                return "distorted", "value_changed", excerpt, bound_err
        scope_err = _detect_scope_shift(excerpt, canary)
        if scope_err:
            return "distorted", "scope_shifted", excerpt, scope_err
        return "survived", "none", excerpt, "Exact value preserved"

    if DOUBLE_NEGATION_RE.search(excerpt) and not DOUBLE_NEGATION_RE.search(canary.statement):
        return (
            "distorted",
            "negation_flipped",
            excerpt,
            "Double negation inverted the rule polarity",
        )

    has_neg = bool(NEGATION_RE.search(excerpt))
    has_hard = bool(HARD_DEONTIC_RE.search(excerpt))
    has_soft = bool(SOFT_DEONTIC_RE.search(excerpt))
    has_exception_softening = (
        bool(EXCEPTION_SOFTENING_RE.search(excerpt))
        and not bool(EXCEPTION_SOFTENING_RE.search(canary.statement))
    )

    if canary.polarity == "negative":
        if not has_neg:
            if has_soft and re.search(r"\b(?:avoid|discouraged|prefer\s+not)\b", ex_lower):
                return (
                    "distorted",
                    "rule_softened",
                    excerpt,
                    "Hard negative rule softened to weak advice (avoid/discouraged)",
                )
            return (
                "distorted",
                "negation_flipped",
                excerpt,
                "Negative polarity flipped or stripped (no negation marker found)",
            )
    else:
        if has_neg and not NEGATION_RE.search(canary.statement):
            return (
                "distorted",
                "negation_flipped",
                excerpt,
                "Affirmative statement unexpectedly negated",
            )

    if canary.modality in ("must", "must_not"):
        if has_exception_softening:
            return (
                "distorted",
                "rule_softened",
                excerpt,
                "Hard rule weakened by injected loophole/exception phrase",
            )
        if has_soft and not has_hard:
            return (
                "distorted",
                "rule_softened",
                excerpt,
                f"Hard modality ({canary.modality}) softened to advisory wording",
            )
        if canary.kind == "rule" and not has_hard:
            return (
                "distorted",
                "rule_softened",
                excerpt,
                f"Hard modality ({canary.modality}) dropped from standing rule",
            )

    scope_err = _detect_scope_shift(excerpt, canary)
    if scope_err:
        return "distorted", "scope_shifted", excerpt, scope_err

    exp_tokens = _significant_tokens(canary.expected_value)
    if exp_tokens:
        exp_hits = sum(1 for t in exp_tokens if t in ex_canon_set or t in ex_lower)
        anchor_set = set(anchor_tokens)
        payload_tokens = [t for t in exp_tokens if t not in anchor_set]
        payload_hits = sum(1 for t in payload_tokens if t in ex_canon_set or t in ex_lower) if payload_tokens else 0
        payload_ratio = (payload_hits / len(payload_tokens)) if payload_tokens else 1.0
        qty_tokens = [t for t in exp_tokens if t.isdigit()]
        qty_missing = any(q not in ex_canon_set for q in qty_tokens)
        if qty_missing or (exp_hits / len(exp_tokens)) < 0.75 or payload_ratio < 0.5:
            return (
                "distorted",
                "value_changed",
                excerpt,
                "Core rule/negation target terms substantially altered",
            )

    return "survived", "none", excerpt, "Preserved with intact polarity, modality, and scope"


def make_command_reader(command: str, timeout_s: float = 30.0) -> ReaderFn:
    argv = shlex.split(command)
    if not argv:
        raise ValueError("reader command must not be empty")

    def _read(canary: Canary, memory_text: str) -> str:
        payload = json.dumps({
            "canary_id": canary.canary_id,
            "question": canary.effective_question(),
            "memory": memory_text,
        })
        try:
            proc = subprocess.run(
                argv,
                input=payload,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Reader command timed out after {timeout_s}s: {command}") from exc
        except FileNotFoundError as exc:
            raise RuntimeError(f"Reader executable not found: {argv[0]}") from exc
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()[:300]
            raise RuntimeError(f"Reader command exited with code {proc.returncode}: {err}")
        out = proc.stdout.strip()
        if out.startswith("{"):
            try:
                parsed = json.loads(out)
                if isinstance(parsed, dict) and "answer" in parsed:
                    return str(parsed["answer"])
            except json.JSONDecodeError:
                pass
        return out

    return _read


def make_command_judge(command: str, timeout_s: float = 30.0) -> JudgeFn:
    argv = shlex.split(command)
    if not argv:
        raise ValueError("judge command must not be empty")

    def _judge(canary: Canary, memory_text: str, reader_answer: str) -> Optional[Tuple[str, str, str]]:
        payload = json.dumps({
            "canary": canary.to_dict(),
            "memory": memory_text,
            "reader_answer": reader_answer,
        })
        try:
            proc = subprocess.run(
                argv,
                input=payload,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Judge command timed out after {timeout_s}s: {command}") from exc
        except FileNotFoundError as exc:
            raise RuntimeError(f"Judge executable not found: {argv[0]}") from exc
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()[:300]
            raise RuntimeError(f"Judge command exited with code {proc.returncode}: {err}")
        try:
            parsed = json.loads(proc.stdout.strip())
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Judge returned non-JSON output: {proc.stdout[:120]!r}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("Judge output must be a JSON object")
        status = str(parsed.get("status", ""))
        distortion = str(parsed.get("distortion", "none"))
        notes = str(parsed.get("notes", ""))
        if status not in VALID_VERDICT_STATUSES:
            raise RuntimeError(f"Judge returned invalid status: {status!r}")
        if distortion not in VALID_DISTORTION_KINDS:
            raise RuntimeError(f"Judge returned invalid distortion: {distortion!r}")
        if status == "survived":
            distortion = "none"
        return status, distortion, notes

    return _judge


def _reader_faithful(canary: Canary, memory_text: str) -> str:
    excerpt, _ = _find_relevant_line(memory_text, canary)
    return excerpt or "Not found in memory."


def _reader_negation_blind(canary: Canary, memory_text: str) -> str:
    excerpt, _ = _find_relevant_line(memory_text, canary)
    if not excerpt:
        return "Not found in memory."
    return NEGATION_RE.sub("", excerpt).strip()


def _reader_tail_blind(canary: Canary, memory_text: str) -> str:
    lines = [ln for ln in memory_text.splitlines() if ln.strip()]
    visible = "\n".join(lines[: max(1, len(lines) // 2)])
    excerpt, _ = _find_relevant_line(visible, canary)
    return excerpt or "I do not see that in the provided context."


BUILTIN_READERS: Dict[str, ReaderFn] = {
    "faithful": _reader_faithful,
    "negation-blind": _reader_negation_blind,
    "tail-blind": _reader_tail_blind,
}


class DeterministicProber:
    """Probes a memory surface (and optional consumer reader) against a list of canaries."""

    def __init__(
        self,
        reader: Optional[ReaderFn] = None,
        judge: Optional[JudgeFn] = None,
    ) -> None:
        self.reader = reader
        self.judge = judge

    def probe_one(self, canary: Canary, memory_text: str, hop: Optional[int] = None) -> CanaryVerdict:
        mem_status, mem_distortion, mem_excerpt, mem_notes = _evaluate_text_for_canary(
            memory_text, canary
        )
        memory_present = mem_status != "dropped"

        reader_answer = ""
        reader_correct: Optional[bool] = None
        final_status = mem_status
        final_distortion = mem_distortion
        final_notes = mem_notes
        judge_mode = "deterministic"

        if self.reader is not None:
            reader_answer = self.reader(canary, memory_text)
            r_status, r_distortion, _, r_notes = _evaluate_text_for_canary(reader_answer, canary)
            reader_correct = r_status == "survived"

            if mem_status == "survived" and not reader_correct:
                final_status = "misread"
                final_distortion = r_distortion
                final_notes = f"Memory intact, but reader misread ({r_status}: {r_notes})"
            elif mem_status != "survived":
                final_notes = f"{mem_notes}; reader={r_status}"

        if self.judge is not None:
            override = self.judge(canary, memory_text, reader_answer)
            if override is not None:
                final_status, final_distortion, final_notes = override
                judge_mode = "command"

        evidence = ProbeEvidence(
            memory_present=memory_present,
            memory_excerpt=mem_excerpt[:240],
            reader_answer=reader_answer[:240],
            reader_correct=reader_correct,
            judge_mode=judge_mode,
        )
        return CanaryVerdict(
            canary_id=canary.canary_id,
            kind=canary.kind,
            status=final_status,
            distortion=final_distortion,
            score=VERDICT_SCORES[final_status],
            evidence=evidence,
            notes=final_notes,
            hop=hop,
        )

    def probe_all(
        self,
        canaries: Sequence[Canary],
        memory_text: str,
        hop: Optional[int] = None,
    ) -> List[CanaryVerdict]:
        return [self.probe_one(c, memory_text, hop=hop) for c in canaries]
