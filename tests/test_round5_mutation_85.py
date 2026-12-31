"""Round 5: targeted tests pushing mutation kill rate past 85% across adapters, extract, prober, core, CLI."""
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
    make_command_compactor,
)
from recallparity.cli import main as cli_main
from recallparity.core import Canary, get_preset_canaries
from recallparity.extract import extract_canaries_from_text
from recallparity.prober import DeterministicProber, make_command_judge, make_command_reader


class TestRound5MutationKills(unittest.TestCase):
    def test_adapters_nested_parent_dirs_and_empty_compactor_drop(self) -> None:
        canaries = get_preset_canaries("default-engineering")
        with tempfile.TemporaryDirectory() as td:
            # Nested nonexistent parent dirs for PlainFile, A2A, LocalStore, SummaryChain
            pf = PlainFileAdapter(str(Path(td) / "a" / "b" / "AGENTS.md"))
            pf.plant(canaries)
            self.assertTrue(pf.path.exists())

            a2a = A2AHandoffAdapter(str(Path(td) / "c" / "d" / "ho.json"))
            a2a.plant(canaries)
            # Compactor returning empty string strips items cleanly
            a2a.compact(cycles=1, compactor=lambda s, c: "")
            self.assertEqual(a2a.read_surface(), "")

            ls = LocalStoreAdapter(store_path=str(Path(td) / "e" / "f" / "mem.json"))
            ls.plant(canaries)
            self.assertIn("REL-2026-KESTREL-94", ls.read_surface())

            # List-root JSON store and dict with no 'memories' key
            list_p = Path(td) / "list_store.json"
            list_p.write_text(json.dumps([{"content": "Item from content field"}]), encoding="utf-8")
            self.assertEqual(LocalStoreAdapter(store_path=str(list_p)).read_surface(), "Item from content field")

            empty_obj = Path(td) / "empty_obj.json"
            empty_obj.write_text("{}", encoding="utf-8")
            self.assertEqual(LocalStoreAdapter(store_path=str(empty_obj)).read_surface(), "")

            # Compactor exiting non-zero with empty stderr
            bad = make_command_compactor(f'{sys.executable} -c "import sys; sys.exit(1)"')
            with self.assertRaises(RuntimeError):
                bad("hello", 1)

    def test_extract_skips_multiline_comments_tilde_fences_tables_urls_callouts(self) -> None:
        doc = """
# Heading with MUST ignore
<!--
NEVER extract this multi-line comment rule.
-->
~~~
NEVER extract inside tilde fence.
~~~
.. directive:: NEVER extract RST directive.
| col | NEVER extract table row |
---
https://example.com/NEVER-extract-url
> [!NOTE]
> MUST keep real blockquote standing rule in production.
"""
        extracted = extract_canaries_from_text(doc, max_canaries=10)
        self.assertEqual(len(extracted), 1)
        self.assertIn("blockquote standing rule", extracted[0].statement)
        self.assertEqual(extracted[0].scope, "production")

    def test_prober_malformed_json_reader_and_non_dict_judge(self) -> None:
        c = get_preset_canaries("default-engineering")[0]
        # Starts with '{' but invalid JSON -> falls back to raw string
        r = make_command_reader(f'{sys.executable} -c "print(\'{{not json\')"')
        self.assertEqual(r(c, c.statement), "{not json")

        # Judge returning JSON list instead of object -> RuntimeError
        j = make_command_judge(f'{sys.executable} -c "print(\'[1, 2]\')"')
        with self.assertRaises(RuntimeError):
            j(c, c.statement, "")

        # Canary with empty alias ignored cleanly
        c_alias = Canary(
            canary_id="ca1",
            kind="token",
            statement="Tag is TAG-99.",
            expected_value="TAG-99",
            aliases=("", "tag-99"),
        )
        self.assertEqual(DeterministicProber().probe_one(c_alias, "Tag is tag-99.").status, "survived")

    def test_core_from_dict_missing_optional_fields(self) -> None:
        c = Canary.from_dict({
            "canary_id": "m1",
            "kind": "token",
            "statement": "Token is T-1.",
            "expected_value": "T-1",
            "aliases": None,
            "tags": None,
            "metadata": None,
        })
        self.assertEqual(c.aliases, ())
        self.assertEqual(c.tags, ())
        self.assertEqual(c.metadata, {})


if __name__ == "__main__":
    unittest.main()
