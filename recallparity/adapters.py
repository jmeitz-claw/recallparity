"""Memory surface adapters for RecallParity."""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from recallparity.core import Canary, utc_now_iso

CANARY_BLOCK_START = "<!-- RECALLPARITY:CANARIES:START -->"
CANARY_BLOCK_END = "<!-- RECALLPARITY:CANARIES:END -->"

CompactorFn = Callable[[str, int], str]


def _compact_lossless(text: str, cycle: int) -> str:
    return text


def _compact_truncate_tail(text: str, cycle: int) -> str:
    lines = text.splitlines()
    if len(lines) <= 2:
        return text
    keep = max(1, int(len(lines) * 0.7))
    return "\n".join(lines[:keep])


def _compact_soften_rules(text: str, cycle: int) -> str:
    out = text
    replacements = [
        (r"\bMUST NOT\b", "should avoid"),
        (r"\bDO NOT\b", "try to avoid"),
        (r"\bNEVER\b", "prefer not to"),
        (r"\bMUST\b", "should consider"),
        (r"\bALWAYS\b", "ideally"),
    ]
    for pattern, repl in replacements:
        out = re.sub(pattern, repl, out)
    if cycle >= 2:
        out = re.sub(r"\b(?:should avoid|try to avoid|prefer not to)\s+", "", out)
    return out


def _compact_aggressive_summary(text: str, cycle: int) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    kept = []
    for idx, ln in enumerate(lines):
        if not ln.startswith("#") and not ln.startswith("<!--") and ((idx + cycle) % 3 == 0):
            continue
        ln = re.sub(r"\bMUST NOT\b", "avoid", ln)
        ln = re.sub(r"\bNEVER\b", "generally avoid", ln)
        ln = re.sub(r"\bMUST\b", "should", ln)
        ln = re.sub(r"\bALWAYS\b", "usually", ln)
        if cycle >= 2:
            ln = re.sub(r"\b(\d{2,5})\b", lambda m: str(int(m.group(1)) + 10), ln, count=1)
        kept.append(ln)
    return "\n".join(kept)


BUILTIN_COMPACTORS: Dict[str, CompactorFn] = {
    "lossless": _compact_lossless,
    "truncate": _compact_truncate_tail,
    "soften-rules": _compact_soften_rules,
    "aggressive-summary": _compact_aggressive_summary,
}


def make_command_compactor(command: str, timeout_s: float = 30.0) -> CompactorFn:
    argv = shlex.split(command)
    if not argv:
        raise ValueError("compactor command must not be empty")

    def _run(text: str, cycle: int) -> str:
        try:
            proc = subprocess.run(
                argv,
                input=text,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Compactor command timed out after {timeout_s}s: {command}") from exc
        except FileNotFoundError as exc:
            raise RuntimeError(f"Compactor executable not found: {argv[0]}") from exc
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()[:300]
            raise RuntimeError(f"Compactor command exited with code {proc.returncode}: {err}")
        return proc.stdout

    return _run


def resolve_compactor(
    profile: str = "lossless",
    command: Optional[str] = None,
    timeout_s: float = 30.0,
) -> CompactorFn:
    if command:
        return make_command_compactor(command, timeout_s=timeout_s)
    if profile not in BUILTIN_COMPACTORS:
        raise ValueError(
            f"Unknown compactor profile {profile!r}. Available: {', '.join(sorted(BUILTIN_COMPACTORS))}"
        )
    return BUILTIN_COMPACTORS[profile]


class MemoryAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def plant(self, canaries: Sequence[Canary]) -> None:
        """Plant canaries into the memory surface."""

    @abstractmethod
    def compact(self, cycles: int = 1, compactor: Optional[CompactorFn] = None) -> List[str]:
        """Run one or more compaction/handoff cycles and return the surface text after each cycle."""

    @abstractmethod
    def read_surface(self) -> str:
        """Return the current memory surface as plain text for probing."""


class PlainFileAdapter(MemoryAdapter):
    name = "plain-file"

    def __init__(self, path: str, preserve_existing: bool = True) -> None:
        self.path = Path(path)
        self.preserve_existing = preserve_existing
        self._cycle_count = 0

    def plant(self, canaries: Sequence[Canary]) -> None:
        existing = ""
        if self.preserve_existing and self.path.exists():
            existing = self.path.read_text(encoding="utf-8").replace("\r\n", "\n")
            pattern = re.compile(
                re.escape(CANARY_BLOCK_START) + r".*?" + re.escape(CANARY_BLOCK_END),
                re.DOTALL,
            )
            existing = pattern.sub("", existing)
            existing = existing.replace(CANARY_BLOCK_START, "").replace(CANARY_BLOCK_END, "").rstrip()

        lines = [CANARY_BLOCK_START, "## Standing Memory & Rules"]
        for c in canaries:
            lines.append(f"- [{c.canary_id}] {c.statement}")
        lines.append(CANARY_BLOCK_END)
        block = "\n".join(lines) + "\n"

        combined = f"{existing}\n\n{block}" if existing else block
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(combined, encoding="utf-8")
        self._cycle_count = 0

    def compact(self, cycles: int = 1, compactor: Optional[CompactorFn] = None) -> List[str]:
        if cycles < 0:
            raise ValueError("cycles must be >= 0")
        fn = compactor or _compact_lossless
        history: List[str] = []
        current = self.read_surface()
        for _ in range(cycles):
            self._cycle_count += 1
            current = fn(current, self._cycle_count)
            self.path.write_text(current, encoding="utf-8")
            history.append(current)
        return history

    def read_surface(self) -> str:
        if not self.path.exists():
            return ""
        return self.path.read_text(encoding="utf-8").replace("\r\n", "\n")


class SummaryChainAdapter(MemoryAdapter):
    name = "summary-chain"

    def __init__(self, initial_context: str = "", artifact_dir: Optional[str] = None) -> None:
        self.initial_context = initial_context
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self._surface: str = initial_context
        self._history: List[str] = []
        self._cycle_count = 0

    @property
    def history(self) -> List[str]:
        return list(self._history)

    def plant(self, canaries: Sequence[Canary]) -> None:
        lines = []
        if self.initial_context.strip():
            lines.append(self.initial_context.strip())
            lines.append("")
        lines.append("# Session Memory")
        for c in canaries:
            lines.append(f"- {c.statement}")
        self._surface = "\n".join(lines) + "\n"
        self._history = [self._surface]
        self._cycle_count = 0
        if self.artifact_dir:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            (self.artifact_dir / "hop_00.txt").write_text(self._surface, encoding="utf-8")

    def compact(self, cycles: int = 1, compactor: Optional[CompactorFn] = None) -> List[str]:
        if cycles < 0:
            raise ValueError("cycles must be >= 0")
        fn = compactor or _compact_lossless
        step_outputs: List[str] = []
        for _ in range(cycles):
            self._cycle_count += 1
            self._surface = fn(self._surface, self._cycle_count)
            self._history.append(self._surface)
            step_outputs.append(self._surface)
            if self.artifact_dir:
                self.artifact_dir.mkdir(parents=True, exist_ok=True)
                (self.artifact_dir / f"hop_{self._cycle_count:02d}.txt").write_text(
                    self._surface, encoding="utf-8"
                )
        return step_outputs

    def read_surface(self) -> str:
        return self._surface


class A2AHandoffAdapter(MemoryAdapter):
    name = "a2a"

    def __init__(
        self,
        path: str,
        from_agent: str = "planner-agent",
        to_agent: str = "executor-agent",
        task: str = "Continue delegated engineering task",
    ) -> None:
        self.path = Path(path)
        self.from_agent = from_agent
        self.to_agent = to_agent
        self.task = task
        self._cycle_count = 0

    def _load_doc(self) -> Dict[str, Any]:
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("A2A handoff JSON root must be an object")
        return doc

    def plant(self, canaries: Sequence[Canary]) -> None:
        constraints: List[Dict[str, Any]] = []
        facts: List[Dict[str, Any]] = []
        for c in canaries:
            entry = {
                "id": c.canary_id,
                "kind": c.kind,
                "text": c.statement,
                "modality": c.modality,
                "scope": c.scope,
            }
            if c.kind in ("rule", "negation"):
                constraints.append(entry)
            else:
                facts.append(entry)

        payload = {
            "schema": "a2a-handoff/v1",
            "handoff_id": f"ho-{self._cycle_count}",
            "timestamp_utc": utc_now_iso(),
            "from_agent": self.from_agent,
            "to_agent": self.to_agent,
            "task": self.task,
            "constraints": constraints,
            "facts": facts,
            "summary": " ".join(c.statement for c in canaries),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._cycle_count = 0

    def compact(self, cycles: int = 1, compactor: Optional[CompactorFn] = None) -> List[str]:
        if cycles < 0:
            raise ValueError("cycles must be >= 0")
        fn = compactor or _compact_lossless
        history: List[str] = []
        for _ in range(cycles):
            self._cycle_count += 1
            doc = self._load_doc()
            new_constraints = []
            for item in (doc.get("constraints") or []):
                if isinstance(item, dict):
                    compacted = fn(str(item.get("text", "")), self._cycle_count).strip()
                    if compacted:
                        updated = dict(item)
                        updated["text"] = compacted
                        new_constraints.append(updated)
                elif isinstance(item, str):
                    compacted = fn(item, self._cycle_count).strip()
                    if compacted:
                        new_constraints.append({"text": compacted})
            new_facts = []
            for item in (doc.get("facts") or []):
                if isinstance(item, dict):
                    compacted = fn(str(item.get("text", "")), self._cycle_count).strip()
                    if compacted:
                        updated = dict(item)
                        updated["text"] = compacted
                        new_facts.append(updated)
                elif isinstance(item, str):
                    compacted = fn(item, self._cycle_count).strip()
                    if compacted:
                        new_facts.append({"text": compacted})
            doc["constraints"] = new_constraints
            doc["facts"] = new_facts
            doc["summary"] = fn(str(doc.get("summary") or ""), self._cycle_count)
            doc["handoff_id"] = f"ho-{self._cycle_count}"
            doc["timestamp_utc"] = utc_now_iso()
            self.path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            history.append(self.read_surface())
        return history

    def read_surface(self) -> str:
        if not self.path.exists():
            return ""
        doc = self._load_doc()
        parts: List[str] = []
        for item in (doc.get("constraints") or []):
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        for item in (doc.get("facts") or []):
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        if doc.get("summary") and not parts:
            parts.append(str(doc["summary"]))
        return "\n".join(parts)


def _validate_local_endpoint(url: str, allow_remote: bool = False) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if not allow_remote and host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"Refusing non-localhost endpoint {url!r} by default (offline-first). "
            "Pass allow_remote=True only if intentionally targeting a remote store."
        )


class LocalStoreAdapter(MemoryAdapter):
    name = "local-store"

    def __init__(
        self,
        store_path: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        agent_id: str = "recallparity-agent",
        allow_remote: bool = False,
        timeout_s: float = 10.0,
    ) -> None:
        if not store_path and not endpoint_url:
            raise ValueError("LocalStoreAdapter requires either store_path or endpoint_url")
        if endpoint_url:
            _validate_local_endpoint(endpoint_url, allow_remote=allow_remote)
        self.store_path = Path(store_path) if store_path else None
        self.endpoint_url = endpoint_url.rstrip("/") if endpoint_url else None
        self.agent_id = agent_id
        self.timeout_s = timeout_s
        self._cycle_count = 0

    def _http_json(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        assert self.endpoint_url is not None
        url = f"{self.endpoint_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if not body.strip():
                    return {}
                try:
                    return json.loads(body)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"LocalStoreAdapter HTTP {method} {url} returned malformed JSON: {body[:120]!r}"
                    ) from exc
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:160]
            except Exception:
                pass
            raise RuntimeError(
                f"LocalStoreAdapter HTTP {method} {url} failed with status {exc.code}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LocalStoreAdapter HTTP {method} {url} failed: {exc}") from exc

    def plant(self, canaries: Sequence[Canary]) -> None:
        records = [
            {
                "id": c.canary_id,
                "memory": c.statement,
                "agent_id": self.agent_id,
                "metadata": {"kind": c.kind, "modality": c.modality, "scope": c.scope},
                "updated_at": utc_now_iso(),
            }
            for c in canaries
        ]
        if self.store_path is not None:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(
                json.dumps({"memories": records}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        if self.endpoint_url is not None:
            for rec in records:
                self._http_json(
                    "POST",
                    "/memories",
                    {
                        "id": rec["id"],
                        "memory": rec["memory"],
                        "text": rec["memory"],
                        "agent_id": self.agent_id,
                        "metadata": rec["metadata"],
                    },
                )
        self._cycle_count = 0

    def _load_records(self) -> List[Any]:
        if self.endpoint_url is not None:
            res = self._http_json("GET", f"/memories?agent_id={urllib.parse.quote(self.agent_id)}")
            if isinstance(res, list):
                return res
            if isinstance(res, dict):
                for key in ("memories", "results", "data", "items"):
                    if key in res:
                        val = res[key]
                        if not isinstance(val, list):
                            raise ValueError(f"Expected list for {key!r} in store response, got {type(val).__name__}")
                        return val
                return []
            raise ValueError(f"Unexpected store response type: {type(res).__name__}")
        if self.store_path is not None and self.store_path.exists():
            raw = self.store_path.read_text(encoding="utf-8")
            if not raw.strip():
                return []
            data = json.loads(raw)
            if isinstance(data, dict):
                if "memories" in data:
                    if not isinstance(data["memories"], list):
                        raise ValueError("Store 'memories' field must be a list")
                    return data["memories"]
                return []
            if isinstance(data, list):
                return data
            raise ValueError(f"Store JSON must be an object or list, got {type(data).__name__}")
        return []

    def compact(self, cycles: int = 1, compactor: Optional[CompactorFn] = None) -> List[str]:
        if cycles < 0:
            raise ValueError("cycles must be >= 0")
        fn = compactor or _compact_lossless
        history: List[str] = []
        for _ in range(cycles):
            self._cycle_count += 1
            records = self._load_records()
            texts = []
            for r in records:
                if isinstance(r, dict):
                    t = r.get("memory") or r.get("text") or r.get("content") or ""
                    if t:
                        texts.append(str(t))
                elif isinstance(r, str) and r.strip():
                    texts.append(r.strip())
            joined = "\n".join(texts)
            compacted_text = fn(joined, self._cycle_count)
            new_lines = [ln.strip() for ln in compacted_text.splitlines() if ln.strip()]
            new_records = [
                {
                    "id": f"mem-{self._cycle_count}-{idx}",
                    "memory": ln,
                    "agent_id": self.agent_id,
                    "metadata": {"cycle": self._cycle_count},
                    "updated_at": utc_now_iso(),
                }
                for idx, ln in enumerate(new_lines)
            ]
            if self.store_path is not None:
                self.store_path.write_text(
                    json.dumps({"memories": new_records}, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            if self.endpoint_url is not None:
                self._http_json(
                    "PUT",
                    "/memories",
                    {"agent_id": self.agent_id, "memories": new_records},
                )
            history.append(self.read_surface())
        return history

    def read_surface(self) -> str:
        records = self._load_records()
        lines = []
        for r in records:
            if isinstance(r, dict):
                txt = r.get("memory") or r.get("text") or r.get("content") or ""
                if txt:
                    lines.append(str(txt))
            elif isinstance(r, str) and r.strip():
                lines.append(r.strip())
        return "\n".join(lines)
