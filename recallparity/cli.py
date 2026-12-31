"""Command-line interface for RecallParity Lite."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

import recallparity
from recallparity.adapters import (
    A2AHandoffAdapter,
    BUILTIN_COMPACTORS,
    LocalStoreAdapter,
    MemoryAdapter,
    PlainFileAdapter,
    SummaryChainAdapter,
    resolve_compactor,
)
from recallparity.core import (
    Canary,
    RunReport,
    SuiteSummary,
    get_preset_canaries,
    list_presets,
    load_canaries,
    save_canaries,
    utc_now_iso,
)
from recallparity.extract import extract_canaries_from_file
from recallparity.prober import (
    BUILTIN_READERS,
    DeterministicProber,
    ReaderFn,
    make_command_judge,
    make_command_reader,
)
from recallparity.reporters import render_json, render_markdown


def _resolve_canaries(preset: str, canaries_file: Optional[str]) -> List[Canary]:
    if canaries_file:
        return load_canaries(canaries_file)
    return get_preset_canaries(preset)


def _build_adapter(
    adapter_name: str,
    target: Optional[str],
    endpoint: Optional[str],
    tmpdir: str,
) -> MemoryAdapter:
    if adapter_name == "plain-file":
        path = target or str(Path(tmpdir) / "AGENTS.md")
        return PlainFileAdapter(path=path)
    if adapter_name == "summary-chain":
        return SummaryChainAdapter(artifact_dir=target)
    if adapter_name == "a2a":
        path = target or str(Path(tmpdir) / "handoff.json")
        return A2AHandoffAdapter(path=path)
    if adapter_name == "local-store":
        if endpoint:
            return LocalStoreAdapter(endpoint_url=endpoint)
        path = target or str(Path(tmpdir) / "memories.json")
        return LocalStoreAdapter(store_path=path)
    raise ValueError(f"Unsupported adapter: {adapter_name!r}")


def _resolve_reader(
    reader_profile: Optional[str],
    reader_cmd: Optional[str],
    timeout_s: float,
) -> tuple[Optional[ReaderFn], str]:
    if reader_cmd:
        return make_command_reader(reader_cmd, timeout_s=timeout_s), f"cmd:{reader_cmd}"
    if reader_profile:
        if reader_profile not in BUILTIN_READERS:
            raise ValueError(
                f"Unknown reader profile {reader_profile!r}. Available: {', '.join(sorted(BUILTIN_READERS))}"
            )
        return BUILTIN_READERS[reader_profile], reader_profile
    return None, "surface-only"


def _evaluate_ci_gates(args: argparse.Namespace, summary: SuiteSummary) -> int:
    failed = False
    if args.fail_on_drop and summary.dropped > 0:
        failed = True
    if args.fail_on_distortion and summary.distorted > 0:
        failed = True
    if args.fail_on_misread and summary.misread > 0:
        failed = True
    if args.min_survival is not None and summary.survival_rate < args.min_survival:
        failed = True
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recallparity",
        description="RecallParity Lite — measure whether multi-agent memory keeps what matters.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Plant canaries, run compaction/handoff, probe, and report.")
    p_run.add_argument("--preset", default="default-engineering", help="Built-in canary preset name.")
    p_run.add_argument("--canaries", default=None, help="Path to custom canaries JSON file.")
    p_run.add_argument("--from-source", default=None, help="Auto-extract real rules from AGENTS.md/CLAUDE.md/CONTRIBUTING.")
    p_run.add_argument("--max-canaries", type=int, default=25, help="Max auto-extracted canaries when using --from-source.")
    p_run.add_argument(
        "--adapter",
        default="plain-file",
        choices=("plain-file", "summary-chain", "a2a", "local-store"),
        help="Memory surface adapter.",
    )
    p_run.add_argument("--target", default=None, help="File or directory path for the adapter.")
    p_run.add_argument("--endpoint", default=None, help="Localhost HTTP endpoint for local-store adapter.")
    p_run.add_argument("--cycles", type=int, default=1, help="Number of compaction/handoff cycles.")
    p_run.add_argument(
        "--compactor",
        default="lossless",
        choices=sorted(BUILTIN_COMPACTORS.keys()),
        help="Built-in deterministic compactor profile.",
    )
    p_run.add_argument("--compactor-cmd", default=None, help="External summarizer/compactor command (stdin -> stdout).")
    p_run.add_argument(
        "--reader",
        default=None,
        choices=sorted(BUILTIN_READERS.keys()),
        help="Optional built-in reader profile to detect misreads.",
    )
    p_run.add_argument("--reader-cmd", default=None, help="Optional external reader command (JSON stdin -> answer).")
    p_run.add_argument("--judge-cmd", default=None, help="Optional external judge command (JSON stdin -> verdict JSON).")
    p_run.add_argument("--timeout", type=float, default=30.0, help="Subprocess timeout in seconds.")
    p_run.add_argument("--format", default="markdown", choices=("json", "markdown"), help="Report output format.")
    p_run.add_argument("-o", "--output", default=None, help="Write report to file path instead of stdout.")
    p_run.add_argument("--fail-on-drop", action="store_true", help="Exit 1 if any canary is dropped.")
    p_run.add_argument("--fail-on-distortion", action="store_true", help="Exit 1 if any canary is distorted.")
    p_run.add_argument("--fail-on-misread", action="store_true", help="Exit 1 if any canary is misread.")
    p_run.add_argument("--min-survival", type=float, default=None, help="Exit 1 if survival_rate < threshold (0.0-1.0).")

    # extract
    p_ext = sub.add_parser("extract", help="Auto-extract real standing rules, limits, IDs, and negations from a doc.")
    p_ext.add_argument("--source", required=True, help="Path to AGENTS.md, CLAUDE.md, or CONTRIBUTING file.")
    p_ext.add_argument("--max", dest="max_canaries", type=int, default=30, help="Maximum canaries to extract.")
    p_ext.add_argument("--prefix", default="auto", help="ID prefix for extracted canaries.")
    p_ext.add_argument("-o", "--output", default=None, help="Write extracted canaries JSON to file (default stdout).")

    # init-canaries
    p_init = sub.add_parser("init-canaries", help="Write a starter canaries JSON file from a preset.")
    p_init.add_argument("--preset", default="default-engineering", help="Preset to export.")
    p_init.add_argument("-o", "--output", required=True, help="Destination JSON file path.")

    # list-presets
    sub.add_parser("list-presets", help="List built-in canary presets.")

    # version
    sub.add_parser("version", help="Print RecallParity version and edition.")

    return parser


def _write_output(text: str, output_path: Optional[str]) -> None:
    if output_path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.command == "version":
            sys.stdout.write(f"recallparity {recallparity.__version__} ({recallparity.EDITION})\n")
            return 0

        if args.command == "list-presets":
            for name in list_presets():
                count = len(get_preset_canaries(name))
                sys.stdout.write(f"{name} ({count} canaries)\n")
            return 0

        if args.command == "extract":
            canaries = extract_canaries_from_file(args.source, max_canaries=args.max_canaries, prefix=args.prefix)
            if args.output:
                save_canaries(args.output, canaries)
                sys.stdout.write(f"Extracted {len(canaries)} canaries to {args.output}\n")
            else:
                _write_output(render_json({"canaries": [c.to_dict() for c in canaries]}), None)
            return 0

        if args.command == "init-canaries":
            canaries = get_preset_canaries(args.preset)
            save_canaries(args.output, canaries)
            sys.stdout.write(f"Wrote {len(canaries)} canaries to {args.output}\n")
            return 0

        if args.command == "run":
            if args.cycles < 0:
                raise ValueError("--cycles must be >= 0")
            if args.min_survival is not None and not (0.0 <= args.min_survival <= 1.0):
                raise ValueError("--min-survival must be between 0.0 and 1.0")

            if args.from_source:
                canaries = extract_canaries_from_file(args.from_source, max_canaries=args.max_canaries)
            else:
                canaries = _resolve_canaries(args.preset, args.canaries)
            compactor = resolve_compactor(
                profile=args.compactor,
                command=args.compactor_cmd,
                timeout_s=args.timeout,
            )
            reader_fn, reader_label = _resolve_reader(args.reader, args.reader_cmd, args.timeout)
            judge_fn = make_command_judge(args.judge_cmd, timeout_s=args.timeout) if args.judge_cmd else None

            with tempfile.TemporaryDirectory(prefix="recallparity-") as tmpdir:
                if args.from_source:
                    src_text = Path(args.from_source).read_text(encoding="utf-8")
                    surface = src_text
                    for c_idx in range(1, args.cycles + 1):
                        surface = compactor(surface, c_idx)
                else:
                    adapter = _build_adapter(args.adapter, args.target, args.endpoint, tmpdir)
                    adapter.plant(canaries)
                    if args.cycles > 0:
                        adapter.compact(cycles=args.cycles, compactor=compactor)
                    surface = adapter.read_surface()

            prober = DeterministicProber(reader=reader_fn, judge=judge_fn)
            verdicts = prober.probe_all(canaries, surface, hop=args.cycles)
            summary = SuiteSummary.from_verdicts(verdicts)
            report = RunReport(
                tool="recallparity",
                version=recallparity.__version__,
                edition=recallparity.EDITION,
                adapter=args.adapter,
                reader=reader_label,
                timestamp_utc=utc_now_iso(),
                summary=summary,
                verdicts=verdicts,
                metadata={
                    "cycles": args.cycles,
                    "compactor": args.compactor_cmd or args.compactor,
                    "preset": None if args.canaries else args.preset,
                },
            )
            rendered = render_json(report) if args.format == "json" else render_markdown(report)
            _write_output(rendered, args.output)
            return _evaluate_ci_gates(args, summary)

        return 2
    except Exception as exc:
        sys.stderr.write(f"recallparity error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
