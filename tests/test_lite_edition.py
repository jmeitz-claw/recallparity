"""Strict leak and edition-separation tests proving RecallParity Lite contains zero Pro code."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import recallparity
from recallparity.cli import build_parser, main as cli_main

PRO_MODULES = (
    "recallparity.rule_survival",
    "recallparity.cross_model",
    "recallparity.html_report",
    "recallparity.pin_list",
)

PRO_FILES = (
    "rule_survival.py",
    "cross_model.py",
    "html_report.py",
    "pin_list.py",
)

PRO_COMMANDS = ("survival", "cross-model", "pin-list")


class TestLiteEditionSeparation(unittest.TestCase):
    def test_edition_marker_is_lite_and_pro_modules_unimportable(self) -> None:
        self.assertEqual(recallparity.EDITION, "lite")
        for mod in PRO_MODULES:
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module(mod)

    def test_lite_package_directory_has_no_pro_files(self) -> None:
        pkg_dir = Path(recallparity.__file__).parent
        files = {p.name for p in pkg_dir.glob("*.py")}
        for pro_file in PRO_FILES:
            self.assertNotIn(pro_file, files)

    def test_lite_cli_excludes_pro_subcommands_and_html_format(self) -> None:
        parser = build_parser()
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        choices = set(sub_actions[0].choices.keys())
        self.assertTrue({"run", "extract", "init-canaries", "list-presets", "version"}.issubset(choices))
        for pro_cmd in PRO_COMMANDS:
            self.assertNotIn(pro_cmd, choices)

        # Ensure --format html is rejected by Lite CLI
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cli_main(["run", "--format", "html"])
        self.assertEqual(rc, 2)

    def test_lite_version_and_json_report_say_lite(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["version"])
        self.assertEqual(rc, 0)
        self.assertIn("(lite)", out.getvalue())

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            rc = cli_main(["run", "--format", "json", "-o", str(p)])
            self.assertEqual(rc, 0)
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(data["edition"], "lite")


if __name__ == "__main__":
    unittest.main()
