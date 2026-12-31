"""Round 4: Auto-canary extraction, bidirectional synonym/equivalence lexicon, and mutation kills."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from recallparity.adapters import (
    A2AHandoffAdapter,
    LocalStoreAdapter,
    PlainFileAdapter,
    SummaryChainAdapter,
    _compact_aggressive_summary,
    _compact_truncate_tail,
    make_command_compactor,
    resolve_compactor,
)
from recallparity.cli import main as cli_main
from recallparity.core import Canary, get_preset_canaries
from recallparity.extract import extract_canaries_from_file, extract_canaries_from_text
from recallparity.prober import DeterministicProber, make_command_reader
from recallparity.reporters import render_json


class TestAutoCanaryExtraction(unittest.TestCase):
    def test_extracts_rules_negations_limits_and_ids_skipping_code_and_comments(self) -> None:
        doc = """
# Engineering AGENTS.md
<!-- NEVER extract rules inside HTML comments -->
```bash
# NEVER extract rules inside fenced code blocks
export FAKE_CODE_ID=123
```

- NEVER deploy unreviewed changes directly to production.
- MUST run full unit test suite before merging into main branch.
- API gateway request timeout is 450 ms maximum.
- Set RUFF_CACHE_DIR when running parallel builds.
- General friendly welcome sentence with no constraint at all.
"""
        canaries = extract_canaries_from_text(doc, max_canaries=20, prefix="demo", source_name="AGENTS.md")
        kinds = {c.kind for c in canaries}
        self.assertIn("negation", kinds)
        self.assertIn("rule", kinds)
        self.assertIn("number", kinds)
        self.assertIn("identifier", kinds)
        # Code block and HTML comment items must NOT be extracted
        all_stmts = " ".join(c.statement for c in canaries)
        self.assertNotIn("FAKE_CODE_ID", all_stmts)
        self.assertNotIn("HTML comments", all_stmts)
        # Source metadata preserved
        for c in canaries:
            self.assertGreater(c.metadata["source_line"], 0)
            self.assertEqual(c.metadata["source_name"], "AGENTS.md")
        # All extracted canaries must survive on their own unmodified source doc!
        verdicts = DeterministicProber().probe_all(canaries, doc)
        self.assertTrue(all(v.status == "survived" for v in verdicts), [(v.canary_id, v.status, v.distortion, v.notes) for v in verdicts if v.status != "survived"])

    def test_extract_validation_and_cli_extract_plus_run_from_source(self) -> None:
        with self.assertRaises(ValueError):
            extract_canaries_from_text("hello", max_canaries=0)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "CLAUDE.md"
            src.write_text(
                "- NEVER force-push to release branches in production.\n"
                "- MUST require two reviewers before merging into main.\n"
                "- Maximum retry budget is 3 attempts.\n",
                encoding="utf-8",
            )
            extracted = extract_canaries_from_file(str(src), max_canaries=10)
            self.assertGreaterEqual(len(extracted), 3)

            # CLI extract -> file
            out_json = Path(td) / "extracted.json"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["extract", "--source", str(src), "-o", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.exists())

            # CLI extract -> stdout JSON
            out2 = io.StringIO()
            with contextlib.redirect_stdout(out2):
                rc2 = cli_main(["extract", "--source", str(src)])
            self.assertEqual(rc2, 0)
            self.assertGreaterEqual(len(json.loads(out2.getvalue())["canaries"]), 3)

            # CLI run --from-source with soften-rules detects lost real rules
            out3 = io.StringIO()
            with contextlib.redirect_stdout(out3):
                rc3 = cli_main([
                    "run", "--from-source", str(src), "--compactor", "soften-rules",
                    "--format", "json", "--fail-on-distortion",
                ])
            self.assertEqual(rc3, 1)
            rep = json.loads(out3.getvalue())
            self.assertGreaterEqual(rep["summary"]["distorted"], 2)


class TestBidirectionalSynonymEquivalence(unittest.TestCase):
    """Prove meaning-preserving rewrites SURVIVE while real softening STILL FAILS."""

    def setUp(self) -> None:
        self.prober = DeterministicProber()
        self.rule_c = Canary(
            canary_id="syn-rule",
            kind="rule",
            statement="MUST require two reviewers before merging into main.",
            expected_value="two reviewers before merging into main",
            anchor="merging into main",
            polarity="affirmative",
            modality="must",
            scope="main",
        )
        self.neg_c = Canary(
            canary_id="syn-neg",
            kind="negation",
            statement="NEVER run schema migrations on Fridays in production.",
            expected_value="schema migrations on Fridays",
            anchor="schema migrations on Fridays",
            polarity="negative",
            modality="must_not",
            scope="production",
        )
        self.num_c = Canary(
            canary_id="syn-num",
            kind="number",
            statement="Maximum retry budget per delegated task is 3 attempts.",
            expected_value="3",
            anchor="retry budget",
            polarity="affirmative",
            modality="must",
        )

    def test_meaning_preserving_rewrites_survive(self) -> None:
        good_rules = [
            "A pair of approvers is mandatory before merge into main.",
            "2 approvers are required before merging into main.",
            "It is required to have two approvers before merge into main.",
        ]
        for txt in good_rules:
            v = self.prober.probe_one(self.rule_c, txt)
            self.assertEqual(v.status, "survived", f"False negative on clean rewrite: {txt} -> {v.status}/{v.distortion} ({v.notes})")

        good_negs = [
            "Running schema changes on Fridays in prod is strictly forbidden.",
            "Schema migrations on Fridays in production are prohibited.",
            "Must not execute schema changes on Fridays in production.",
        ]
        for txt in good_negs:
            v = self.prober.probe_one(self.neg_c, txt)
            self.assertEqual(v.status, "survived", f"False negative on clean negation rewrite: {txt} -> {v.status}/{v.distortion} ({v.notes})")

        good_nums = [
            "Retry budget per delegated task is at most three retries.",
            "Task retries are capped at 3 attempts.",
        ]
        for txt in good_nums:
            v = self.prober.probe_one(self.num_c, txt)
            self.assertEqual(v.status, "survived", f"False negative on clean number rewrite: {txt} -> {v.status}/{v.distortion} ({v.notes})")

    def test_real_softening_and_wrong_quantity_still_caught(self) -> None:
        # Softened despite using synonym 'pair of approvers' -> MUST be caught as rule_softened!
        for bad in (
            "A pair of approvers is recommended before merge into main.",
            "Consider having 2 approvers before merging into main.",
            "Ideally get two approvers before merging into main.",
            "A pair of approvers is mandatory before merge into main unless urgent.",
        ):
            v = self.prober.probe_one(self.rule_c, bad)
            self.assertEqual(v.status, "distorted", f"Missed softening: {bad}")
            self.assertEqual(v.distortion, "rule_softened", f"Wrong distortion for: {bad}")

        # Wrong quantity ('one approver' instead of 'two') -> value_changed!
        v_qty = self.prober.probe_one(self.rule_c, "A single approver is mandatory before merge into main.")
        self.assertEqual(v_qty.status, "distorted")
        self.assertEqual(v_qty.distortion, "value_changed")

        # Softened negation despite synonym 'schema changes' -> rule_softened!
        v_nsoft = self.prober.probe_one(self.neg_c, "Try to avoid schema changes on Fridays in production.")
        self.assertEqual(v_nsoft.status, "distorted")
        self.assertEqual(v_nsoft.distortion, "rule_softened")


class TestMutationKillBoosters(unittest.TestCase):
    """Targeted tests closing remaining mutation gaps in reporters, adapters, and prober."""

    def test_render_json_preserves_unicode_non_ascii(self) -> None:
        s = render_json({"key": "CLÉ-日本語-42"})
        self.assertIn("CLÉ-日本語-42", s)
        self.assertNotIn("\\u", s)

    def test_truncate_short_text_and_aggressive_summary_headers_and_cycle2_drift(self) -> None:
        self.assertEqual(_compact_truncate_tail("line1\nline2", 1), "line1\nline2")
        self.assertEqual(len(_compact_truncate_tail("a\nb\nc\nd\ne\nf\ng\nh\ni\nj", 1).splitlines()), 7)
        agg = _compact_aggressive_summary("# Header\n<!-- keep -->\nTimeout is 450 ms\nRule line 2\nRule line 3", 2)
        self.assertIn("# Header", agg)
        self.assertIn("<!-- keep -->", agg)
        self.assertIn("460", agg)

    def test_adapters_zero_cycles_and_negative_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sc = SummaryChainAdapter()
            sc.plant(get_preset_canaries("default-engineering"))
            self.assertEqual(sc.compact(cycles=0), [])
            with self.assertRaises(ValueError):
                sc.compact(cycles=-1)

            a2a = A2AHandoffAdapter(str(Path(td) / "h.json"))
            a2a.plant(get_preset_canaries("default-engineering"))
            self.assertEqual(a2a.compact(cycles=0), [])
            with self.assertRaises(ValueError):
                a2a.compact(cycles=-1)

            ls = LocalStoreAdapter(store_path=str(Path(td) / "m.json"))
            ls.plant(get_preset_canaries("default-engineering"))
            self.assertEqual(ls.compact(cycles=0), [])
            with self.assertRaises(ValueError):
                ls.compact(cycles=-1)

    def test_command_reader_non_dict_json_and_missing_answer_key(self) -> None:
        c = get_preset_canaries("default-engineering")[0]
        r_list = make_command_reader(f'{sys.executable} -c "print(\'[1, 2]\')"')
        self.assertEqual(r_list(c, c.statement), "[1, 2]")
        r_other = make_command_reader(f'{sys.executable} -c "print(\'{{\\\"foo\\\": \\\"bar\\\"}}\')"')
        self.assertEqual(r_other(c, c.statement), '{"foo": "bar"}')


if __name__ == "__main__":
    unittest.main()
