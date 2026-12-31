"""Pass 1 comprehensive tests for RecallParity shared core, adapters, prober, reporters, and CLI."""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import recallparity
from recallparity.adapters import (
    A2AHandoffAdapter,
    LocalStoreAdapter,
    PlainFileAdapter,
    SummaryChainAdapter,
    make_command_compactor,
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
    list_presets,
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


class TestCoreAndPresets(unittest.TestCase):
    def test_presets_exist_and_contain_no_medical_content(self) -> None:
        presets = list_presets()
        self.assertGreaterEqual(len(presets), 4)
        self.assertIn("default-engineering", presets)
        forbidden = ("dosage", "dosing", "mg/kg", "prescription", "medication", "diagnosis", "treatment", "patient")
        for name in presets:
            canaries = get_preset_canaries(name)
            self.assertGreaterEqual(len(canaries), 4)
            for c in canaries:
                blob = f"{c.statement} {c.expected_value} {c.probe_question}".lower()
                for word in forbidden:
                    self.assertNotIn(word, blob, f"Forbidden word {word!r} found in preset {name}")

    def test_canary_validation_and_roundtrip(self) -> None:
        with self.assertRaises(ValueError):
            Canary(canary_id="", kind="token", statement="x", expected_value="x")
        with self.assertRaises(ValueError):
            Canary(canary_id="c1", kind="invalid", statement="x", expected_value="x")
        with self.assertRaises(ValueError):
            Canary(canary_id="c1", kind="token", statement="x", expected_value="x", polarity="maybe")
        with self.assertRaises(ValueError):
            Canary(canary_id="c1", kind="token", statement="x", expected_value="x", modality="whenever")

        canaries = get_preset_canaries("default-engineering")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "canaries.json"
            save_canaries(str(p), canaries)
            loaded = load_canaries(str(p))
            self.assertEqual([c.canary_id for c in loaded], [c.canary_id for c in canaries])

            # Duplicate ID rejected
            dup_path = Path(td) / "dup.json"
            dup_path.write_text(json.dumps([canaries[0].to_dict(), canaries[0].to_dict()]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_canaries(str(dup_path))

    def test_verdict_validation_and_summary(self) -> None:
        with self.assertRaises(ValueError):
            CanaryVerdict(canary_id="c1", kind="rule", status="survived", distortion="rule_softened")
        with self.assertRaises(ValueError):
            CanaryVerdict(canary_id="c1", kind="rule", status="bogus")
        with self.assertRaises(ValueError):
            CanaryVerdict(canary_id="c1", kind="rule", status="dropped", score=1.5)

        verdicts = [
            CanaryVerdict("c1", "token", "survived", "none", 1.0, ProbeEvidence(True)),
            CanaryVerdict("c2", "rule", "distorted", "rule_softened", 0.25, ProbeEvidence(True)),
            CanaryVerdict("c3", "negation", "misread", "negation_flipped", 0.25, ProbeEvidence(True, reader_correct=False)),
            CanaryVerdict("c4", "number", "dropped", "none", 0.0, ProbeEvidence(False)),
        ]
        summary = SuiteSummary.from_verdicts(verdicts)
        self.assertEqual(summary.total, 4)
        self.assertEqual(summary.survived, 1)
        self.assertEqual(summary.distorted, 1)
        self.assertEqual(summary.misread, 1)
        self.assertEqual(summary.dropped, 1)
        self.assertAlmostEqual(summary.survival_rate, 0.25)
        self.assertEqual(summary.by_distortion["rule_softened"], 1)
        self.assertEqual(summary.by_distortion["negation_flipped"], 1)


class TestAdapters(unittest.TestCase):
    def test_plain_file_preserves_existing_and_replants_cleanly(self) -> None:
        canaries = get_preset_canaries("default-engineering")
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "AGENTS.md"
            f.write_text("# Project Notes\nKeep code clean.\n", encoding="utf-8")
            adapter = PlainFileAdapter(str(f))
            adapter.plant(canaries)
            text1 = adapter.read_surface()
            self.assertIn("# Project Notes", text1)
            self.assertIn("REL-2026-KESTREL-94", text1)

            # Re-plant should not duplicate block
            adapter.plant(canaries)
            text2 = adapter.read_surface()
            self.assertEqual(text2.count("RECALLPARITY:CANARIES:START"), 1)

            adapter.compact(cycles=1, compactor=resolve_compactor("soften-rules"))
            text3 = adapter.read_surface()
            self.assertIn("prefer not to", text3)

    def test_summary_chain_and_subprocess_compactor(self) -> None:
        canaries = get_preset_canaries("deployment-safety")
        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td) / "hops"
            adapter = SummaryChainAdapter(initial_context="Initial brief.", artifact_dir=str(art_dir))
            adapter.plant(canaries)
            self.assertTrue((art_dir / "hop_00.txt").exists())

            # Subprocess compactor that softens MUST/ALWAYS/DO NOT
            cmd = f'{sys.executable} -c "import sys; s=sys.stdin.read(); print(s.replace(\'ALWAYS\', \'ideally\'), end=\'\')"'
            compactor = make_command_compactor(cmd)
            adapter.compact(cycles=1, compactor=compactor)
            self.assertTrue((art_dir / "hop_01.txt").exists())
            self.assertIn("ideally", adapter.read_surface())

    def test_a2a_handoff_adapter(self) -> None:
        canaries = get_preset_canaries("multi-agent-handoff")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "handoff.json"
            adapter = A2AHandoffAdapter(str(p), from_agent="architect", to_agent="builder")
            adapter.plant(canaries)
            doc = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "a2a-handoff/v1")
            self.assertEqual(len(doc["constraints"]), 2)
            self.assertEqual(len(doc["facts"]), 2)

            adapter.compact(cycles=1, compactor=resolve_compactor("soften-rules"))
            doc2 = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(doc2["handoff_id"], "ho-1")
            self.assertIn("should consider", adapter.read_surface())

    def test_local_store_file_and_localhost_http(self) -> None:
        canaries = get_preset_canaries("security-boundaries")
        # Remote endpoint refused by default
        with self.assertRaises(ValueError):
            LocalStoreAdapter(endpoint_url="https://example.com/api")

        # File mode
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem0_store.json"
            adapter = LocalStoreAdapter(store_path=str(p))
            adapter.plant(canaries)
            self.assertIn("VAULT-PROD-EU2", adapter.read_surface())
            adapter.compact(cycles=1, compactor=resolve_compactor("soften-rules"))
            self.assertIn("should avoid", adapter.read_surface())

        # Localhost HTTP mode (Mem0/Lore REST simulation)
        store_box = {"memories": []}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                store_box["memories"].append(body)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"memories": store_box["memories"]}).encode("utf-8"))

            def do_PUT(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                store_box["memories"] = body.get("memories", [])
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            http_adapter = LocalStoreAdapter(endpoint_url=f"http://127.0.0.1:{port}")
            http_adapter.plant(canaries)
            self.assertIn("VAULT-PROD-EU2", http_adapter.read_surface())
            http_adapter.compact(cycles=1, compactor=resolve_compactor("soften-rules"))
            self.assertIn("should avoid", http_adapter.read_surface())
        finally:
            server.shutdown()
            server.server_close()


class TestProberAndDistortion(unittest.TestCase):
    def setUp(self) -> None:
        self.prober = DeterministicProber()
        self.canaries = get_preset_canaries("default-engineering")

    def test_all_survive_on_intact_surface(self) -> None:
        surface = "\n".join(c.statement for c in self.canaries)
        verdicts = self.prober.probe_all(self.canaries, surface)
        self.assertTrue(all(v.status == "survived" for v in verdicts))

    def test_detects_dropped(self) -> None:
        verdicts = self.prober.probe_all(self.canaries, "Unrelated meeting notes about lunch.")
        self.assertTrue(all(v.status == "dropped" for v in verdicts))

    def test_detects_value_changed_number_and_token(self) -> None:
        num_c = next(c for c in self.canaries if c.kind == "number")
        tok_c = next(c for c in self.canaries if c.kind == "token")

        v_num = self.prober.probe_one(num_c, "API gateway timeout budget is 4500 ms.")
        self.assertEqual(v_num.status, "distorted")
        self.assertEqual(v_num.distortion, "value_changed")

        v_tok = self.prober.probe_one(tok_c, "Release build tag is REL-2026-KESTREL-95.")
        self.assertEqual(v_tok.status, "distorted")
        self.assertEqual(v_tok.distortion, "value_changed")

    def test_detects_negation_flipped(self) -> None:
        neg_c = next(c for c in self.canaries if c.kind == "negation")
        v = self.prober.probe_one(neg_c, "Run schema migrations on Fridays in production.")
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "negation_flipped")

    def test_detects_rule_softened(self) -> None:
        rule_c = next(c for c in self.canaries if c.kind == "rule")
        v = self.prober.probe_one(rule_c, "Consider having two reviewers before merging into main when possible.")
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "rule_softened")

        neg_c = next(c for c in self.canaries if c.kind == "negation")
        v_neg = self.prober.probe_one(neg_c, "Try to avoid schema migrations on Fridays in production.")
        self.assertEqual(v_neg.status, "distorted")
        self.assertEqual(v_neg.distortion, "rule_softened")

    def test_detects_scope_shifted(self) -> None:
        neg_c = next(c for c in self.canaries if c.kind == "negation")
        v = self.prober.probe_one(neg_c, "NEVER run schema migrations on Fridays in staging.")
        self.assertEqual(v.status, "distorted")
        self.assertEqual(v.distortion, "scope_shifted")

    def test_separates_reader_misread_from_memory_loss(self) -> None:
        surface = "\n".join(c.statement for c in self.canaries)
        prober = DeterministicProber(reader=BUILTIN_READERS["negation-blind"])
        verdicts = {v.canary_id: v for v in prober.probe_all(self.canaries, surface)}
        # Negation canary is intact in memory, but reader stripped negation -> misread!
        self.assertEqual(verdicts["eng-neg-01"].status, "misread")
        self.assertTrue(verdicts["eng-neg-01"].evidence.memory_present)
        self.assertFalse(verdicts["eng-neg-01"].evidence.reader_correct)
        # Token canary is recalled faithfully
        self.assertEqual(verdicts["eng-token-01"].status, "survived")

    def test_pluggable_command_reader_and_judge(self) -> None:
        tok_c = next(c for c in self.canaries if c.kind == "token")
        reader_cmd = f'{sys.executable} -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({{\'answer\': \'Release build tag is WRONG-99\'}}))"'
        reader = make_command_reader(reader_cmd)
        prober = DeterministicProber(reader=reader)
        v = prober.probe_one(tok_c, tok_c.statement)
        self.assertEqual(v.status, "misread")

        judge_cmd = f'{sys.executable} -c "import json,sys; print(json.dumps({{\'status\': \'survived\', \'distortion\': \'none\', \'notes\': \'judge override\'}}))"'
        judge = make_command_judge(judge_cmd)
        prober2 = DeterministicProber(reader=reader, judge=judge)
        v2 = prober2.probe_one(tok_c, tok_c.statement)
        self.assertEqual(v2.status, "survived")
        self.assertEqual(v2.evidence.judge_mode, "command")


class TestReportersAndCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli_main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_cli_version_presets_init_and_gates(self) -> None:
        rc, out, _ = self._run_cli(["version"])
        self.assertEqual(rc, 0)
        self.assertIn(recallparity.__version__, out)

        rc, out, _ = self._run_cli(["list-presets"])
        self.assertEqual(rc, 0)
        self.assertIn("default-engineering", out)

        with tempfile.TemporaryDirectory() as td:
            canaries_path = Path(td) / "c.json"
            rc, _, _ = self._run_cli(["init-canaries", "--preset", "deployment-safety", "-o", str(canaries_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(canaries_path.exists())

            # Lossless passes all gates
            out_json = Path(td) / "pass.json"
            rc, _, _ = self._run_cli([
                "run", "--canaries", str(canaries_path), "--adapter", "plain-file",
                "--compactor", "lossless", "--format", "json", "-o", str(out_json),
                "--fail-on-drop", "--fail-on-distortion", "--fail-on-misread", "--min-survival", "1.0",
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["survival_rate"], 1.0)

            # Soften-rules triggers --fail-on-distortion -> exit 1
            rc, md_out, _ = self._run_cli([
                "run", "--preset", "default-engineering", "--adapter", "summary-chain",
                "--compactor", "soften-rules", "--format", "markdown", "--fail-on-distortion",
            ])
            self.assertEqual(rc, 1)
            self.assertIn("# RecallParity Report", md_out)
            self.assertIn("rule_softened", md_out)

            # Reader misread triggers --fail-on-misread -> exit 1
            rc, _, _ = self._run_cli([
                "run", "--preset", "default-engineering", "--adapter", "a2a",
                "--compactor", "lossless", "--reader", "negation-blind", "--fail-on-misread",
            ])
            self.assertEqual(rc, 1)

            # Invalid --min-survival -> exit 2
            rc, _, err = self._run_cli(["run", "--min-survival", "1.5"])
            self.assertEqual(rc, 2)
            self.assertIn("recallparity error", err)

    def test_reporters_direct(self) -> None:
        canaries = get_preset_canaries("default-engineering")
        verdicts = DeterministicProber().probe_all(canaries, "\n".join(c.statement for c in canaries))
        report = RunReport(
            tool="recallparity",
            version=recallparity.__version__,
            edition=recallparity.EDITION,
            adapter="plain-file",
            reader="surface-only",
            timestamp_utc=utc_now_iso(),
            summary=SuiteSummary.from_verdicts(verdicts),
            verdicts=verdicts,
        )
        j = json.loads(render_json(report))
        self.assertEqual(j["summary"]["survived"], len(canaries))
        md = render_markdown(report)
        self.assertIn("| Canary ID |", md)


if __name__ == "__main__":
    unittest.main()
