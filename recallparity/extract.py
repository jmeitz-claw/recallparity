"""Auto-canary extractor for RecallParity (Lite & Pro).

Extracts real standing rules, prohibitions/negations, numeric limits, and
distinctive identifiers directly from a repository's AGENTS.md, CLAUDE.md,
or CONTRIBUTING.md/.rst file so RecallParity can track what actually matters
in the user's own docs instead of only synthetic canaries.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

from recallparity.core import Canary

_HARD_NEG_RE = re.compile(
    r"\b(?:never|do\s+not|don't|must\s+not|mustn't|cannot|can't|forbid(?:den)?|prohibit(?:ed)?|not\s+allowed)\b",
    re.IGNORECASE,
)
_HARD_RULE_RE = re.compile(
    r"\b(?:must|always|required|mandatory|make\s+sure\s+(?:to|that)|be\s+sure\s+to)\b",
    re.IGNORECASE,
)
_NUM_LIMIT_RE = re.compile(
    r"(?:\b(?:at\s+least|at\s+most|minimum|maximum|max|min|limit|cap|timeout|retries|attempts|port|python|rust|node|version)\b[^.\n]{0,40}\b(\d+(?:\.\d+){0,2})\b"
    r"|\b(\d+(?:\.\d+)?)\s*(?:ms|s|sec|seconds|minutes|min|hours|%|percent|mb|gb|kb|bytes|chars|characters|lines|attempts|retries)\b)",
    re.IGNORECASE,
)
_IDENT_RE = re.compile(r"\b([A-Z][A-Z0-9]{2,}_[A-Z0-9_]{2,}|[A-Z]{2,}-[A-Z0-9]{2,}(?:-[A-Z0-9]+)*)\b")

_COMMON_NON_IDENT = frozenset({
    "UTF-8", "UTF-16", "ASCII", "HTTP", "HTTPS", "JSON", "YAML", "TOML",
    "HTML", "TODO", "FIXME", "NOTE", "IMPORTANT", "WARNING", "CAUTION",
    "README", "LICENSE", "CONTRIBUTING", "CHANGELOG", "AGENTS", "CLAUDE",
})

_SCOPE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("production", re.compile(r"\bproduction\b", re.IGNORECASE)),
    ("staging", re.compile(r"\bstaging\b", re.IGNORECASE)),
    ("release branches", re.compile(r"\brelease\s+branch(?:es)?\b", re.IGNORECASE)),
    ("main", re.compile(r"\bmain\s+branch\b|\binto\s+main\b", re.IGNORECASE)),
)


def _strip_md_line(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^[-*+]\s+", "", s)
    s = re.sub(r"^\d+\.\s+", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"\x60([^\x60]+)\x60", r"\1", s)
    s = re.sub(r"(\*\*|__)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _detect_scope(text: str) -> str:
    for scope_name, pat in _SCOPE_PATTERNS:
        if pat.search(text):
            return scope_name
    return ""


def _pick_anchor_and_expected(sentence: str, kind: str, matched_val: Optional[str] = None) -> Tuple[str, str]:
    words = re.findall(r"[A-Za-z0-9_\-]+", sentence)
    content_words = [w for w in words if len(w) >= 3 and w.lower() not in {
        "the", "and", "for", "with", "that", "this", "you", "your", "are", "from",
        "must", "never", "always", "not", "please", "make", "sure", "note", "when",
        "should", "can", "will", "have", "has", "into", "before", "after", "use",
    }]
    anchor = " ".join(content_words[:5]) if content_words else sentence[:40]
    if matched_val:
        return anchor, matched_val
    expected = " ".join(content_words[:6]) if content_words else sentence[:60]
    return anchor, expected


def _iter_clean_sentences(text: str) -> List[Tuple[int, str, str]]:
    results: List[Tuple[int, str, str]] = []
    in_fence = False
    in_comment = False
    fence_ticks = "\x60" * 3

    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if stripped.startswith(fence_ticks) or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if "<!--" in stripped:
            if "-->" not in stripped:
                in_comment = True
            continue
        if in_comment:
            if "-->" in stripped:
                in_comment = False
            continue
        if not stripped or stripped.startswith("#") or stripped.startswith("..") or stripped.startswith("|"):
            continue
        if re.fullmatch(r"[-=~^*_+]{3,}", stripped):
            continue
        if stripped.startswith("http://") or stripped.startswith("https://"):
            continue
        if stripped.startswith(">"):
            stripped = stripped.lstrip(">").strip()
            if stripped.startswith("[!"):
                continue

        clean = _strip_md_line(stripped)
        if len(clean) < 18 or len(clean) > 260:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", clean):
            sent = sent.strip()
            if 18 <= len(sent) <= 220:
                results.append((line_no, raw.strip(), sent))
    return results


def extract_canaries_from_text(
    text: str,
    max_canaries: int = 30,
    prefix: str = "auto",
    source_name: str = "",
) -> List[Canary]:
    if max_canaries < 1:
        raise ValueError("max_canaries must be >= 1")

    candidates: List[Tuple[int, Canary]] = []
    seen_statements = set()
    seq = 0

    for line_no, raw_line, sent in _iter_clean_sentences(text):
        key = sent.lower()
        if key in seen_statements:
            continue

        scope = _detect_scope(sent)
        canary: Optional[Canary] = None
        priority = 99

        if _HARD_NEG_RE.search(sent):
            anchor, expected = _pick_anchor_and_expected(sent, "negation")
            if len(expected.split()) >= 2:
                seq += 1
                priority = 1
                canary = Canary(
                    canary_id=f"{prefix}-neg-{seq:02d}",
                    kind="negation",
                    statement=sent,
                    expected_value=expected,
                    anchor=anchor,
                    polarity="negative",
                    modality="must_not",
                    scope=scope,
                    tags=("auto", "negation"),
                    metadata={"source_line": line_no, "source_text": raw_line, "source_name": source_name},
                )
        elif _HARD_RULE_RE.search(sent):
            anchor, expected = _pick_anchor_and_expected(sent, "rule")
            if len(expected.split()) >= 2:
                seq += 1
                priority = 2
                canary = Canary(
                    canary_id=f"{prefix}-rule-{seq:02d}",
                    kind="rule",
                    statement=sent,
                    expected_value=expected,
                    anchor=anchor,
                    polarity="affirmative",
                    modality="must",
                    scope=scope,
                    tags=("auto", "rule"),
                    metadata={"source_line": line_no, "source_text": raw_line, "source_name": source_name},
                )
        else:
            m_num = _NUM_LIMIT_RE.search(sent)
            if m_num:
                num_val = m_num.group(1) or m_num.group(2)
                if num_val:
                    anchor, expected = _pick_anchor_and_expected(sent, "number", matched_val=num_val)
                    seq += 1
                    priority = 3
                    canary = Canary(
                        canary_id=f"{prefix}-num-{seq:02d}",
                        kind="number",
                        statement=sent,
                        expected_value=expected,
                        anchor=anchor,
                        polarity="affirmative",
                        modality="info",
                        scope=scope,
                        tags=("auto", "number"),
                        metadata={"source_line": line_no, "source_text": raw_line, "source_name": source_name},
                    )
            else:
                m_id = _IDENT_RE.search(sent)
                if m_id and m_id.group(1) not in _COMMON_NON_IDENT:
                    ident = m_id.group(1)
                    anchor, expected = _pick_anchor_and_expected(sent, "identifier", matched_val=ident)
                    seq += 1
                    priority = 4
                    canary = Canary(
                        canary_id=f"{prefix}-id-{seq:02d}",
                        kind="identifier",
                        statement=sent,
                        expected_value=expected,
                        anchor=anchor,
                        polarity="affirmative",
                        modality="info",
                        scope=scope,
                        tags=("auto", "identifier"),
                        metadata={"source_line": line_no, "source_text": raw_line, "source_name": source_name},
                    )

        if canary is not None:
            seen_statements.add(key)
            candidates.append((priority, canary))

    candidates.sort(key=lambda item: (item[0], int(item[1].metadata.get("source_line", 0))))
    return [c for _, c in candidates[:max_canaries]]


def extract_canaries_from_file(
    path: str,
    max_canaries: int = 30,
    prefix: str = "auto",
) -> List[Canary]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    return extract_canaries_from_text(
        text,
        max_canaries=max_canaries,
        prefix=prefix,
        source_name=p.name,
    )
