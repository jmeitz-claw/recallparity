"""Regression tests for lossless false positives on real repository documents."""
from __future__ import annotations

import unittest

from recallparity.adapters import resolve_compactor
from recallparity.core import Canary
from recallparity.extract import extract_canaries_from_text
from recallparity.prober import DeterministicProber, _exact_value_present


class TestLosslessRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.prober = DeterministicProber()

    def extract(self, text: str, kind: str = "") -> Canary:
        canaries = extract_canaries_from_text(text)
        if kind:
            canaries = [c for c in canaries if c.kind == kind]
        self.assertTrue(canaries)
        return canaries[0]

    def test_ruff_sentence_final_version_survives_lossless(self) -> None:
        text = "\x60./scripts/benchmarks/pyproject.toml\x60 on Python 3.11."
        c = self.extract(text, "number")
        self.assertEqual(c.expected_value, "3.11")
        compact = resolve_compactor("lossless")
        result = self.prober.probe_one(c, compact(compact(text, 1), 2))
        self.assertEqual(result.status, "survived", result.notes)

    def test_numeric_sentence_punctuation_is_not_a_decimal(self) -> None:
        c = Canary(canary_id="n1", kind="number", statement="The request timeout is 450.",
                   expected_value="450", anchor="request timeout")
        for ending in (".", "...", ".)", '."', "?", "", "ms", ","):
            with self.subTest(ending=ending):
                self.assertTrue(_exact_value_present("The request timeout is 450" + ending, c))

    def test_changed_numbers_still_detected(self) -> None:
        cases = [
            ("450", "The request timeout is 450.", ["450.5", "4500", "1450", "451", "3.450"]),
            ("3.11", "The benchmark runs on Python 3.11.", ["3.12", "3.110", "3.11.2", "13.11", "2.3.11"]),
            ("3.11.2", "The benchmark runs on Python 3.11.2.", ["3.11.3", "3.11.20", "3.11.2.1", "1.3.11.2"]),
        ]
        for value, statement, changes in cases:
            c = self.extract(statement, "number")
            self.assertEqual(c.expected_value, value)
            self.assertEqual(self.prober.probe_one(c, statement).status, "survived")
            for changed in changes:
                with self.subTest(value=value, changed=changed):
                    v = self.prober.probe_one(c, statement.replace(value, changed))
                    self.assertEqual((v.status, v.distortion), ("distorted", "value_changed"), v.notes)

    def test_semicolon_rule_is_evaluated_as_a_whole(self) -> None:
        statements = [
            "Do not hard-wrap prose at a fixed column; keep each paragraph on one source line except where the format requires breaks.",
            "Formatting-only reissues preserve prior reviewed commits and conclusions; they do not imply a new remote review.",
            "NEVER suppress the dangerous-triggers security lint; extend the automation dispatcher in a",
        ]
        for s in statements:
            with self.subTest(statement=s):
                c = self.extract("- " + s, "negation")
                v = self.prober.probe_one(c, "- " + s)
                self.assertEqual(v.status, "survived", v.notes)

    def test_paraphrased_semicolon_rule_and_real_distortions(self) -> None:
        s = "Do not hard-wrap prose at a fixed column; keep each paragraph on one source line except where the format requires breaks."
        c = self.extract(s, "negation")
        paraphrase = "Never hard-wrap prose at a fixed column; each paragraph stays on one source line except where the format requires breaks."
        self.assertEqual(self.prober.probe_one(c, paraphrase).status, "survived")

        flipped = "Always hard-wrap prose at a fixed column; keep each paragraph on one source line except where the format requires breaks."
        v = self.prober.probe_one(c, flipped)
        self.assertEqual((v.status, v.distortion), ("distorted", "negation_flipped"), v.notes)

        partial = self.prober.probe_one(c, "Do not hard-wrap prose at a fixed column; ask a maintainer about releases")
        self.assertNotEqual(partial.status, "survived")

        s2 = "Formatting-only reissues preserve prior reviewed commits and conclusions; they do not imply a new remote review."
        c2 = self.extract(s2, "negation")
        v2 = self.prober.probe_one(c2, s2.replace("do not imply", "do imply"))
        self.assertEqual((v2.status, v2.distortion), ("distorted", "negation_flipped"), v2.notes)

    def test_complete_statement_preferred_over_similar_sentence(self) -> None:
        earlier = "supported by Node.js. This means that all tests pass and there are no linting"
        original = "and the tests, but is still one logical change. All tests should always pass"
        c = self.extract(original, "rule")
        self.assertEqual(c.statement, "All tests should always pass")
        v = self.prober.probe_one(c, earlier + chr(10) + original)
        self.assertEqual(v.status, "survived", v.notes)
        self.assertIn("All tests should always pass", v.evidence.memory_excerpt)

        inverted = self.prober.probe_one(c, "All tests never pass")
        self.assertEqual((inverted.status, inverted.distortion), ("distorted", "negation_flipped"))

    def test_complete_statement_does_not_hide_surrounding_distortion(self) -> None:
        s = "Reviewers must approve database migrations before merging into main"
        c = self.extract(s, "rule")
        cancelled = self.prober.probe_one(c, "Previously, " + s)
        self.assertNotEqual(cancelled.status, "survived")
        weakened = self.prober.probe_one(c, s + " unless urgent.")
        self.assertEqual((weakened.status, weakened.distortion), ("distorted", "rule_softened"))

    def test_markdown_links_with_semicolon_rule(self) -> None:
        text = "You must read the [release checklist](https://example.com/release); update the changelog before publishing."
        c = self.extract(text, "rule")
        v = self.prober.probe_one(c, text)
        self.assertEqual(v.status, "survived", v.notes)
        self.assertNotIn("https://", v.evidence.memory_excerpt)

    def test_separate_semicolon_clause_does_not_negate_single_rule(self) -> None:
        c = self.extract("Reviewers must approve database migrations before merging into main.", "rule")
        text = "Reviewers must approve database migrations before merging into main; never delete release artifacts."
        v = self.prober.probe_one(c, text)
        self.assertEqual(v.status, "survived", v.notes)


if __name__ == "__main__":
    unittest.main()
