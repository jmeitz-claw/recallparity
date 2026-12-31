"""Hardening Round 3: deep unit & mutation-kill tests across core, adapters, prober, reporters, CLI."""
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
    resolve_compactor,
)
from recallparity.cli import main as cli_main
from recallparity.core import (
    Canary,
    CanaryVerdict,
    ProbeEvidence,
    RunReport,
    SuiteSummary,
    get_preset_canaries,
    load_canaries,
    save_canaries,
    utc_now_iso,
)
from recallparity.prober import (
    BUILTIN_READERS,
    DeterministicProber,
    make_command_judge,
    make_command_reader,
)
from recallparity.reporters import render_json, render_markdown


class TestCoreDeepAndRoundtrips(unittest.TestCase):
    def test_canary_immutability_normalization_and_validation(self) -> None:
        c = Canary(
            canary_id="k1",
            kind="token",
            statement="Key is ABC-123.",
            expected_value="ABC-123",
            aliases=["abc-123"],  # type: ignore[arg-type]
            tags=["t1"],  # type: ignore[arg-type]
            metadata=None,  # type: ignore[arg-type]
        )
        self.assertIsInstance(c.aliases, tuple)
        self.assertIsInstance(c.tags, tuple)
        self.assertEqual(c.metadata, {})
        self.assertEqual(c.effective_anchor(), "ABC-123")
        self.assertIn("ABC-123", c.effective_question())
        with self.assertRaises(Exception):
            c.canary_id = "mutated"  # type: ignore[misc]

        with self.assertRaises(ValueError):
            Canary(canary_id="k2", kind="token", statement="  ", expected_value="X")
        with self.assertRaises(ValueError):
            Canary(canary_id="k2", kind="token", statement="X", expected_value="  ")
        with self.assertRaises(ValueError):
            Canary.from_dict("not-a-dict")  # type: ignore[arg-type]

    def test_verdict_and_evidence_roundtrips_and_hop(self) -> None:
        ev = ProbeEvidence(
            memory_present=True,
            memory_excerpt="ex",
            reader_answer="ans",
            reader_correct=False,
            judge_mode="command",
        )
        ev2 = ProbeEvidence.from_dict(ev.to_dict())
        self.assertEqual(ev2, ev)

        v = CanaryVerdict(
            canary_id="c1",
            kind="rule",
            status="misread",
            distortion="rule_softened",
            score=0.25,
            evidence=ev,
            notes="note",
            hop=3,
        )
        d = v.to_dict()
        self.assertEqual(d["hop"], 3)
        v2 = CanaryVerdict.from_dict(d)
        self.assertEqual(v2.canary_id, "c1")
        self.assertEqual(v2.hop, 3)
        self.assertEqual(v2.distortion, "rule_softened")

    def test_load_save_canaries_nested_dir_and_bad_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "sub" / "dir" / "c.json"
            save_canaries(str(nested), get_preset_canaries("default-engineering"))
            self.assertTrue(nested.exists())
            loaded = load_canaries(str(nested))
            self.assertEqual(len(loaded), 5)

            bad = Path(td) / "bad_root.json"
            bad.write_text('{"wrong_key": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_canaries(str(bad))

            with self.assertRaises(ValueError):
                get_preset_canaries("nonexistent-preset")


class TestAdaptersDeep(unittest.TestCase):
    def test_plain_file_overwrite_mode_and_summary_chain_history(self) -> None:
        canaries = get_preset_canaries("default-engineering")
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "AGENTS.md"
            f.write_text("OLD CONTENT THAT SHOULD BE WIPED\n", encoding="utf-8")
            ad = PlainFileAdapter(str(f), preserve_existing=False)
            ad.plant(canaries)
            self.assertNotIn("OLD CONTENT", ad.read_surface())
            self.assertIn("REL-2026-KESTREL-94", ad.read_surface())

        sc = SummaryChainAdapter(initial_context="Brief")
        sc.plant(canaries)
        self.assertEqual(len(sc.history), 1)
        sc.compact(cycles=2, compactor=resolve_compactor("aggressive-summary"))
        self.assertEqual(len(sc.history), 3)
        self.assertNotEqual(sc.history[0], sc.history[2])

    def test_a2a_summary_fallback_and_local_store_allow_remote(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sum_only.json"
            p.write_text(json.dumps({"constraints": [], "facts": [], "summary": "Fallback summary text"}), encoding="utf-8")
            self.assertEqual(A2AHandoffAdapter(str(p)).read_surface(), "Fallback summary text")

            # allow_remote=True permits construction without raising ValueError
            remote = LocalStoreAdapter(endpoint_url="https://example.invalid/api", allow_remote=True)
            self.assertEqual(remote.endpoint_url, "https://example.invalid/api")

            with self.assertRaises(ValueError):
                resolve_compactor("does-not-exist")


class TestProberAndReportersDeep(unittest.TestCase):
    def test_scope_shift_on_numeric_and_token_canaries(self) -> None:
        prober = DeterministicProber()
        tok = Canary(
            canary_id="s-tok",
            kind="identifier",
            statement="Approved secret vault namespace is VAULT-PROD-EU2 in production.",
            expected_value="VAULT-PROD-EU2",
            anchor="Approved secret vault namespace",
            scope="production",
        )
        v = prober.probe_one(tok, "Approved secret vault namespace is VAULT-PROD-EU2 in staging.")
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "scope_shifted")

    def test_command_reader_plain_text_and_judge_validation(self) -> None:
        c = get_preset_canaries("default-engineering")[0]
        plain_reader = make_command_reader(f'{sys.executable} -c "print(\'Release build tag is REL-2026-KESTREL-94.\')"')
        v = DeterministicProber(reader=plain_reader).probe_one(c, c.statement)
        self.assertEqual(v.status, "survived")
        self.assertTrue(v.evidence.reader_correct)
        self.assertTrue(v.evidence.memory_present)

        # Judge returning invalid distortion raises RuntimeError
        bad_dist_judge = make_command_judge(
            f'{sys.executable} -c "import json; print(json.dumps({{\'status\': \'distorted\', \'distortion\': \'invalid_dist\'}}))"'
        )
        with self.assertRaises(RuntimeError):
            bad_dist_judge(c, c.statement, "")

        # Judge returning survived forces distortion='none'
        force_none_judge = make_command_judge(
            f'{sys.executable} -c "import json; print(json.dumps({{\'status\': \'survived\', \'distortion\': \'rule_softened\', \'notes\': \'ok\'}}))"'
        )
        v2 = DeterministicProber(judge=force_none_judge).probe_one(c, "empty")
        self.assertEqual(v2.status, "survived")
        self.assertEqual(v2.distortion, "none")

        # Memory distorted + reader also wrong -> keeps memory-side distorted verdict and logs reader status
        v3 = DeterministicProber(reader=BUILTIN_READERS["faithful"]).probe_one(
            c, "Release build tag is WRONG-TOKEN."
        )
        self.assertEqual(v3.status, "distorted")
        self.assertIn("reader=distorted", v3.notes)

    def test_reporters_dict_input_and_markdown_distortion_table(self) -> None:
        raw_json = render_json({"hello": "world"})
        self.assertEqual(json.loads(raw_json), {"hello": "world"})

        v = CanaryVerdict(
            canary_id="d1",
            kind="rule",
            status="distorted",
            distortion="rule_softened",
            score=0.25,
            evidence=ProbeEvidence(True),
            notes="pipe | test",
        )
        rep = RunReport(
            tool="recallparity",
            version="0.1.0",
            edition="lite",
            adapter="plain-file",
            reader="surface-only",
            timestamp_utc=utc_now_iso(),
            summary=SuiteSummary.from_verdicts([v]),
            verdicts=[v],
        )
        md = render_markdown(rep)
        self.assertIn("## Distortion Breakdown", md)
        self.assertIn("| `rule_softened` | 1 |", md)
        self.assertIn("pipe \\| test", md)

    def test_cli_fail_on_drop_and_min_survival_and_zero_cycles(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc_drop = cli_main([
                "run", "--preset", "default-engineering", "--adapter", "summary-chain",
                "--cycles", "3", "--compactor", "truncate", "--fail-on-drop",
            ])
        self.assertEqual(rc_drop, 1)

        out2, err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
            rc_zero = cli_main([
                "run", "--preset", "default-engineering", "--cycles", "0", "--min-survival", "1.0",
            ])
        self.assertEqual(rc_zero, 0)

        out3, err3 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out3), contextlib.redirect_stderr(err3):
            rc_neg = cli_main(["run", "--cycles", "-1"])
        self.assertEqual(rc_neg, 2)


if __name__ == "__main__":
    unittest.main()
