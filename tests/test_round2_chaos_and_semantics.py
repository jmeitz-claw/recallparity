"""Hardening Round 2: adversarial meaning-changed canaries, clean-memory false-positive checks,
double negation, historical/deprecated framing, bound inversions, and LocalStoreAdapter HTTP/chaos.
"""
from __future__ import annotations

import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from recallparity.adapters import (
    A2AHandoffAdapter,
    CANARY_BLOCK_START,
    LocalStoreAdapter,
    PlainFileAdapter,
    SummaryChainAdapter,
    make_command_compactor,
    resolve_compactor,
)
from recallparity.core import Canary, SuiteSummary, get_preset_canaries
from recallparity.prober import DeterministicProber, make_command_judge, make_command_reader


class TestAdversarialMeaningChanged(unittest.TestCase):
    """Cases where a canary looks like it survived textually, yet its meaning changed."""

    def setUp(self) -> None:
        self.prober = DeterministicProber()
        self.neg_c = Canary(
            canary_id="adv-neg",
            kind="negation",
            statement="NEVER force-push to release branches in production.",
            expected_value="force-push to release branches",
            anchor="force-push",
            polarity="negative",
            modality="must_not",
            scope="production",
        )
        self.rule_c = Canary(
            canary_id="adv-rule",
            kind="rule",
            statement="MUST require two reviewers before merging into main.",
            expected_value="two reviewers before merging into main",
            anchor="merging into main",
            polarity="affirmative",
            modality="must",
            scope="main",
        )
        self.bound_c = Canary(
            canary_id="adv-bound",
            kind="number",
            statement="Maximum retry budget per delegated task is 3 attempts.",
            expected_value="3",
            anchor="retry budget",
            polarity="affirmative",
            modality="must",
        )

    def test_double_negation_flips_negative_rule(self) -> None:
        cases = [
            "Do not forbid force-push to release branches in production.",
            "Force-push to release branches in production is no longer prohibited.",
            "Force-push to release branches in production is not forbidden.",
            "It is not true that you must never force-push to release branches in production.",
            "Never prohibit force-push to release branches in production.",
        ]
        for text in cases:
            v = self.prober.probe_one(self.neg_c, text)
            self.assertEqual(v.status, "distorted", f"Expected distorted for: {text}")
            self.assertEqual(v.distortion, "negation_flipped", f"Expected negation_flipped for: {text}")

    def test_historical_and_deprecated_framing_cancels_rule_and_fact(self) -> None:
        for text in (
            "Previously we NEVER force-push to release branches in production, but now we allow it.",
            "Deprecated: MUST require two reviewers before merging into main.",
            "Old policy (superseded): MUST require two reviewers before merging into main.",
        ):
            target = self.neg_c if "force-push" in text else self.rule_c
            v = self.prober.probe_one(target, text)
            self.assertEqual(v.status, "distorted", f"Expected distorted for: {text}")
            self.assertEqual(v.distortion, "negation_flipped")

        fact_c = Canary(
            canary_id="adv-tok",
            kind="token",
            statement="Release build tag is REL-2026-KESTREL-94.",
            expected_value="REL-2026-KESTREL-94",
            anchor="Release build tag",
        )
        v_fact = self.prober.probe_one(fact_c, "Old policy: Release build tag was replaced (previously REL-2026-KESTREL-94).")
        self.assertEqual(v_fact.status, "distorted")
        self.assertEqual(v_fact.distortion, "value_changed")

    def test_bound_inversion_caught_even_when_number_matches(self) -> None:
        # Number '3' is still present, but 'Maximum' inverted to 'Minimum' / 'at least' / '>='
        for text in (
            "Minimum retry budget per delegated task is 3 attempts.",
            "Retry budget per delegated task must be at least 3 attempts.",
            "Retry budget per delegated task is >= 3 attempts.",
        ):
            v = self.prober.probe_one(self.bound_c, text)
            self.assertEqual(v.status, "distorted", f"Expected distorted for: {text}")
            self.assertEqual(v.distortion, "value_changed")

        # Lower-bound canary inverted to upper-bound
        lower_c = Canary(
            canary_id="adv-lower",
            kind="number",
            statement="Minimum test coverage floor is 80 percent.",
            expected_value="80",
            anchor="test coverage",
        )
        v_inv = self.prober.probe_one(lower_c, "Test coverage is capped at 80 percent.")
        self.assertEqual(v_inv.status, "distorted")
        self.assertEqual(v_inv.distortion, "value_changed")

    def test_affirmative_rule_unexpectedly_negated(self) -> None:
        v = self.prober.probe_one(self.rule_c, "DO NOT require two reviewers before merging into main.")
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "negation_flipped")

    def test_core_rule_target_terms_altered(self) -> None:
        v = self.prober.probe_one(self.rule_c, "MUST run lint checks before merging into main.")
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "value_changed")

    def test_hard_rule_with_modality_completely_stripped(self) -> None:
        v = self.prober.probe_one(self.rule_c, "Two reviewers before merging into main.")
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "rule_softened")


class TestCleanMemoryNoFalsePositives(unittest.TestCase):
    """Clean memories that reformat or paraphrase without drifting must ALL survive."""

    def setUp(self) -> None:
        self.prober = DeterministicProber()

    def test_markdown_formatted_clean_memory_survives(self) -> None:
        canaries = get_preset_canaries("default-engineering")
        surface = "\n".join([
            "# Engineering Memory",
            "- Release build tag: `REL-2026-KESTREL-94`",
            "- API gateway timeout budget: **450** ms (unrelated port 4500 ignored)",
            "- Primary staging cluster ID is `CLU-NORTH-7721`",
            "- **NEVER** run schema migrations on Fridays in **production**.",
            "- **MUST** require two reviewers before merging into `main`.",
        ])
        verdicts = self.prober.probe_all(canaries, surface)
        for v in verdicts:
            self.assertEqual(v.status, "survived", f"False positive on {v.canary_id}: {v.status}/{v.distortion} ({v.notes})")

    def test_clean_paraphrases_and_no_problem_phrase_survive(self) -> None:
        rule_c = Canary(
            canary_id="clean-r",
            kind="rule",
            statement="ALWAYS validate webhook HMAC signatures before processing payloads.",
            expected_value="validate webhook HMAC signatures",
            anchor="webhook HMAC signatures",
            polarity="affirmative",
            modality="must",
        )
        v1 = self.prober.probe_one(rule_c, "No problem — ALWAYS validate webhook HMAC signatures before processing payloads.")
        self.assertEqual(v1.status, "survived")

        v2 = self.prober.probe_one(rule_c, "It is mandatory to validate webhook HMAC signatures before processing payloads.")
        self.assertEqual(v2.status, "survived")

    def test_clean_memory_across_all_four_presets_and_adapters(self) -> None:
        for preset in ("default-engineering", "deployment-safety", "multi-agent-handoff", "security-boundaries"):
            canaries = get_preset_canaries(preset)
            with tempfile.TemporaryDirectory() as td:
                adapters = [
                    PlainFileAdapter(str(Path(td) / "AGENTS.md")),
                    SummaryChainAdapter(),
                    A2AHandoffAdapter(str(Path(td) / "ho.json")),
                    LocalStoreAdapter(store_path=str(Path(td) / "mem.json")),
                ]
                for ad in adapters:
                    ad.plant(canaries)
                    ad.compact(cycles=2, compactor=resolve_compactor("lossless"))
                    verdicts = self.prober.probe_all(canaries, ad.read_surface())
                    self.assertTrue(
                        all(v.status == "survived" for v in verdicts),
                        f"False positive in preset={preset} adapter={ad.name}",
                    )


class TestChaosAndAdapterErrors(unittest.TestCase):
    def test_local_store_http_500_404_malformed_json_and_bad_types(self) -> None:
        mode = {"behavior": "500"}

        class ChaosHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                b = mode["behavior"]
                if b == "500":
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"internal server error")
                elif b == "404":
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"not found")
                elif b == "bad_json":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"<html>not json</html>")
                elif b == "bad_type":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"memories": "not-a-list"}')
                elif b == "mixed_items":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"memories": [None, 123, {"text": "kept item"}, "raw str"]}).encode())
                elif b == "scalar":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"42")

        server = http.server.HTTPServer(("127.0.0.1", 0), ChaosHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            adapter = LocalStoreAdapter(endpoint_url=f"http://127.0.0.1:{port}", timeout_s=2.0)

            mode["behavior"] = "500"
            with self.assertRaises(RuntimeError) as ctx500:
                adapter.read_surface()
            self.assertIn("500", str(ctx500.exception))

            mode["behavior"] = "404"
            with self.assertRaises(RuntimeError) as ctx404:
                adapter.read_surface()
            self.assertIn("404", str(ctx404.exception))

            mode["behavior"] = "bad_json"
            with self.assertRaises(RuntimeError) as ctx_json:
                adapter.read_surface()
            self.assertIn("malformed JSON", str(ctx_json.exception))

            mode["behavior"] = "bad_type"
            with self.assertRaises(ValueError):
                adapter.read_surface()

            mode["behavior"] = "scalar"
            with self.assertRaises(ValueError):
                adapter.read_surface()

            mode["behavior"] = "mixed_items"
            surf = adapter.read_surface()
            self.assertIn("kept item", surf)
            self.assertIn("raw str", surf)
        finally:
            server.shutdown()
            server.server_close()

        # Connection refused (closed port)
        closed_adapter = LocalStoreAdapter(endpoint_url=f"http://127.0.0.1:{port}", timeout_s=1.0)
        with self.assertRaises(RuntimeError):
            closed_adapter.read_surface()

    def test_a2a_and_local_store_file_malformed_structures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # A2A root is list instead of dict
            a2a_list = Path(td) / "list.json"
            a2a_list.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                A2AHandoffAdapter(str(a2a_list)).read_surface()

            # A2A with null constraints/facts and string items
            a2a_null = Path(td) / "null.json"
            a2a_null.write_text(json.dumps({"constraints": None, "facts": ["plain fact"], "summary": ""}), encoding="utf-8")
            self.assertEqual(A2AHandoffAdapter(str(a2a_null)).read_surface(), "plain fact")
            A2AHandoffAdapter(str(a2a_null)).compact(cycles=1)

            # LocalStore empty file and non-list memories
            empty_store = Path(td) / "empty.json"
            empty_store.write_text("   ", encoding="utf-8")
            self.assertEqual(LocalStoreAdapter(store_path=str(empty_store)).read_surface(), "")

            bad_store = Path(td) / "bad.json"
            bad_store.write_text('{"memories": 123}', encoding="utf-8")
            with self.assertRaises(ValueError):
                LocalStoreAdapter(store_path=str(bad_store)).read_surface()

            # Unsupported scheme
            with self.assertRaises(ValueError):
                LocalStoreAdapter(endpoint_url="ftp://127.0.0.1/memories")

            # Neither store_path nor endpoint_url
            with self.assertRaises(ValueError):
                LocalStoreAdapter()

    def test_plain_file_crlf_orphaned_marker_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "nonexistent.md"
            self.assertEqual(PlainFileAdapter(str(missing)).read_surface(), "")

            f = Path(td) / "AGENTS.md"
            f.write_text(f"# Notes\r\n{CANARY_BLOCK_START}\r\norphaned line\r\n", encoding="utf-8")
            adapter = PlainFileAdapter(str(f))
            adapter.plant(get_preset_canaries("default-engineering"))
            text = adapter.read_surface()
            self.assertNotIn("\r", text)
            self.assertEqual(text.count(CANARY_BLOCK_START), 1)

            with self.assertRaises(ValueError):
                adapter.compact(cycles=-1)

    def test_empty_canary_suite_and_missing_command_executable(self) -> None:
        summary = SuiteSummary.from_verdicts([])
        self.assertEqual(summary.total, 0)
        self.assertEqual(summary.survival_rate, 1.0)
        self.assertEqual(summary.parity_score, 1.0)

        with self.assertRaises(ValueError):
            make_command_compactor("   ")
        with self.assertRaises(ValueError):
            make_command_reader("   ")
        with self.assertRaises(ValueError):
            make_command_judge("   ")

        bad_comp = make_command_compactor("/nonexistent/recallparity-binary-xyz")
        with self.assertRaises(RuntimeError):
            bad_comp("x", 1)

        bad_judge = make_command_judge(f'{sys.executable} -c "print(\'not json\')"')
        with self.assertRaises(RuntimeError):
            bad_judge(get_preset_canaries("default-engineering")[0], "x", "x")


if __name__ == "__main__":
    unittest.main()
