"""JSON and Markdown report renderers for RecallParity (reusable by HandoffFuzz)."""
from __future__ import annotations

import json
from typing import Any, Dict, Union

from recallparity.core import RunReport


def render_json(report: Union[RunReport, Dict[str, Any]]) -> str:
    payload = report.to_dict() if hasattr(report, "to_dict") else report
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def render_markdown(report: RunReport) -> str:
    s = report.summary
    lines = [
        f"# RecallParity Report ({report.edition})",
        "",
        f"- **Version:** {report.version}",
        f"- **Adapter:** `{report.adapter}`",
        f"- **Reader:** `{report.reader}`",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Canaries | {s.total} |",
        f"| Survived | {s.survived} |",
        f"| Dropped | {s.dropped} |",
        f"| Distorted | {s.distorted} |",
        f"| Misread | {s.misread} |",
        f"| Survival Rate | {s.survival_rate * 100:.1f}% |",
        f"| Parity Score | {s.parity_score * 100:.1f}% |",
        "",
    ]

    if s.by_distortion:
        lines.extend([
            "## Distortion Breakdown",
            "",
            "| Distortion Kind | Count |",
            "| --- | --- |",
        ])
        for dist, cnt in sorted(s.by_distortion.items()):
            lines.append(f"| `{dist}` | {cnt} |")
        lines.append("")

    lines.extend([
        "## Verdicts",
        "",
        "| Canary ID | Kind | Status | Distortion | Score | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for v in report.verdicts:
        safe_notes = v.notes.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{v.canary_id}` | {v.kind} | **{v.status}** | `{v.distortion}` | {v.score:.2f} | {safe_notes} |"
        )
    lines.append("")
    return "\n".join(lines)
