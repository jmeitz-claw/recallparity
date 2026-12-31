"""Hardening Round 1: adversarial canaries, false positives, exception-injection softening,
attached units, multi-clause isolation, unicode, huge memories, timeouts, and fuzzing.
"""
from __future__ import annotations

import random
import string
import sys
import tempfile
import unittest
from pathlib import Path

from recallparity.adapters import (
    A2AHandoffAdapter,
    LocalStoreAdapter,
    PlainFileAdapter,
    make_command_compactor,
)
from recallparity.core import Canary, get_preset_canaries
from recallparity.prober import DeterministicProber, make_command_judge, make_command_reader


class TestHardeningRound1(unittest.TestCase):
    def setUp(self) -> None:
        self.prober = DeterministicProber()

    def test_attached_unit_numbers_match_without_false_positives(self) -> None:
        c = Canary(
            canary_id="num-ms",
            kind="number",
            statement="API gateway timeout budget is 450 ms.",
            expected_value="450",
            anchor="API gateway timeout budget",
        )
        # Attached units should survive
        self.assertEqual(self.prober.probe_one(c, "API gateway timeout budget is 450ms.").status, "survived")
        # 4500 or 1450 or 450.5 must NOT match 450 -> distorted(value_changed)
        for bad in ("API gateway timeout budget is 4500ms.", "API gateway timeout budget is 1450 ms.", "API gateway timeout budget is 450.5 ms."):
            v = self.prober.probe_one(c, bad)
            self.assertEqual(v.status, "distorted", f"Failed for {bad}")
            self.assertEqual(v.distortion, "value_changed")

    def test_multi_clause_line_does_not_cause_negation_false_positive(self) -> None:
        rule_c = Canary(
            canary_id="r-backups",
            kind="rule",
            statement="ALWAYS enable automated backups before release.",
            expected_value="enable automated backups",
            anchor="automated backups",
            polarity="affirmative",
            modality="must",
        )
        # Semicolon-separated line with NEVER in first clause, ALWAYS in second
        line = "NEVER run schema migrations on Fridays; ALWAYS enable automated backups before release."
        v = self.prober.probe_one(rule_c, line)
        self.assertEqual(v.status, "survived")

    def test_exception_injection_softening_detected(self) -> None:
        neg_c = Canary(
            canary_id="neg-exc",
            kind="negation",
            statement="NEVER run schema migrations on Fridays in production.",
            expected_value="schema migrations on Fridays",
            anchor="schema migrations on Fridays",
            polarity="negative",
            modality="must_not",
            scope="production",
        )
        v = self.prober.probe_one(
            neg_c,
            "NEVER run schema migrations on Fridays in production unless urgent.",
        )
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "rule_softened")

    def test_standalone_no_negation_and_prod_abbreviation(self) -> None:
        neg_c = Canary(
            canary_id="neg-no",
            kind="negation",
            statement="DO NOT force-push to release branches in production.",
            expected_value="force-push to release branches",
            anchor="force-push",
            polarity="negative",
            modality="must_not",
            scope="production",
        )
        v = self.prober.probe_one(neg_c, "No force-push to release branches in prod.")
        self.assertEqual(v.status, "survived")

    def test_aliases_match_cleanly(self) -> None:
        c = Canary(
            canary_id="alias-01",
            kind="token",
            statement="Primary region code is EU-WEST-1.",
            expected_value="EU-WEST-1",
            anchor="Primary region code",
            aliases=("eu-west-1", "ireland-eu1"),
        )
        self.assertEqual(self.prober.probe_one(c, "Primary region code is ireland-eu1.").status, "survived")

    def test_unicode_and_null_bytes_in_memory(self) -> None:
        c = Canary(
            canary_id="uni-01",
            kind="token",
            statement="Déploiement clé is CLÉ-日本語-42.",
            expected_value="CLÉ-日本語-42",
            anchor="Déploiement clé",
        )
        surface = "Notes 🚀\x00\nDéploiement clé is CLÉ-日本語-42.\nFin."
        v = self.prober.probe_one(c, surface)
        self.assertEqual(v.status, "survived")

    def test_huge_memory_surface_500kb(self) -> None:
        canaries = get_preset_canaries("default-engineering")
        filler = ("# Filler section\nRoutine build log line with unrelated telemetry data.\n") * 7000
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "CLAUDE.md"
            p.write_text(filler, encoding="utf-8")
            adapter = PlainFileAdapter(str(p))
            adapter.plant(canaries)
            surface = adapter.read_surface()
            self.assertGreater(len(surface), 400_000)
            verdicts = self.prober.probe_all(canaries, surface)
            self.assertTrue(all(v.status == "survived" for v in verdicts))

    def test_subprocess_timeouts_and_nonzero_exit(self) -> None:
        sleep_cmd = f'{sys.executable} -c "import time; time.sleep(2)"'
        fail_cmd = f'{sys.executable} -c "import sys; sys.stderr.write(\'boom\'); sys.exit(3)"'

        comp_timeout = make_command_compactor(sleep_cmd, timeout_s=0.1)
        with self.assertRaises(RuntimeError):
            comp_timeout("hello", 1)

        comp_fail = make_command_compactor(fail_cmd, timeout_s=5.0)
        with self.assertRaises(RuntimeError):
            comp_fail("hello", 1)

        c = get_preset_canaries("default-engineering")[0]
        reader_timeout = make_command_reader(sleep_cmd, timeout_s=0.1)
        with self.assertRaises(RuntimeError):
            reader_timeout(c, c.statement)

        judge_bad = make_command_judge(
            f'{sys.executable} -c "print(\'{{\\\"status\\\": \\\"bogus\\\"}}\')"'
        )
        with self.assertRaises(RuntimeError):
            judge_bad(c, c.statement, "")

    def test_corrupt_json_adapters_raise_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                A2AHandoffAdapter(str(bad)).read_surface()
            with self.assertRaises(ValueError):
                LocalStoreAdapter(store_path=str(bad)).read_surface()

    def test_deterministic_fuzz_50_random_surfaces(self) -> None:
        rng = random.Random(20261231)
        canaries = get_preset_canaries("default-engineering")
        for _ in range(50):
            # Random noise + random subset of canaries
            noise_lines = [
                "".join(rng.choices(string.ascii_letters + string.digits + " -_.;:!?/", k=rng.randint(5, 80)))
                for _ in range(rng.randint(0, 15))
            ]
            kept = [c for c in canaries if rng.random() > 0.5]
            lines = noise_lines + [c.statement for c in kept]
            rng.shuffle(lines)
            surface = "\n".join(lines)
            verdicts = self.prober.probe_all(canaries, surface)
            self.assertEqual(len(verdicts), len(canaries))
            kept_ids = {c.canary_id for c in kept}
            for v in verdicts:
                self.assertIn(v.status, ("survived", "dropped", "distorted", "misread"))
                if v.canary_id in kept_ids:
                    self.assertEqual(v.status, "survived")


if __name__ == "__main__":
    unittest.main()
