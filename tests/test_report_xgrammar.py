"""Tests for the single-page evidence report and the optional xgrammar probe."""
import contextlib
import io
import json
import unittest

from v41lab.cli import main
from v41lab.report import collect, render_html, render_markdown
from v41lab.xgrammar_probe import run_probe


class ReportTests(unittest.TestCase):
    def test_seven_sections(self):
        sections = collect()
        self.assertEqual(len(sections), 8)
        self.assertEqual([s.id for s in sections], [
            "kv-layout", "yoco", "sparse-cost", "golden",
            "crosscheck", "dflash", "so-fork", "provenance",
        ])

    def test_markdown_contains_all_commands(self):
        text = render_markdown(collect())
        for token in ("kv-layout", "yoco", "sparse-cost", "golden", "crosscheck", "dflash", "so-fork", "provenance"):
            self.assertIn(token, text)

    def test_html_self_contained(self):
        text = render_html(collect())
        self.assertIn("<!DOCTYPE html>", text)
        self.assertNotIn("http://", text)   # no external resources
        self.assertNotIn("https://", text)

    def test_golden_not_dropped(self):
        golden = [s for s in collect() if s.id == "golden"][0]
        self.assertIn("BLOCKED", json.dumps(golden.result, ensure_ascii=False))

    def test_cli_writes_file(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub" / "evidence.html"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["report", "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            self.assertIn("<!DOCTYPE html>", out.read_text())

    def test_dflash_outside_cli(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["dflash", "--p", "5,2,3", "--q", "1,4,5", "--outside", "2"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["outside"], 2)
        self.assertTrue(data["marginal_equals_target"])
        self.assertEqual(len(data["rows"]), 4)  # 3 vocab + outside


class XgrammarProbeTests(unittest.TestCase):
    def test_status_is_pass_or_skipped(self):
        payload = run_probe()
        self.assertIn(payload["status"], ("PASS", "SKIPPED"))
        if payload["status"] == "PASS":
            names = {c["name"]: c["ok"] for c in payload["checks"]}
            self.assertEqual(len(names), 5)
            self.assertTrue(all(names.values()))
            self.assertEqual(payload["child_copy_without_status"], [0])
            self.assertEqual(payload["child_native_fork"], [1, 3])


if __name__ == "__main__":
    unittest.main()
