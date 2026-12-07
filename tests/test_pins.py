"""The pin manifest is the single source of truth; these tests hold it in place.

Without them, a hand-edited SHA or a stray fallback could quietly re-point the
drift gate at a different revision and every provenance run would still pass.
"""
import json
import tempfile
import unittest
from pathlib import Path

from v41lab import provenance


class PinManifestTests(unittest.TestCase):
    def test_manifest_declares_the_four_audited_repositories(self):
        self.assertEqual(
            sorted(provenance.PINS),
            ["deepgemm", "deepinfer", "flashmla", "v32"],
        )

    def test_every_pin_is_a_full_sha_and_a_repo_url(self):
        for name, entry in provenance.PINS.items():
            with self.subTest(pin=name):
                self.assertEqual(len(entry["commit"]), 40, entry["commit"])
                self.assertTrue(
                    all(c in "0123456789abcdef" for c in entry["commit"]),
                    entry["commit"],
                )
                self.assertTrue(entry["repo"].startswith("https://github.com/"), entry["repo"])

    def test_default_expectation_comes_from_the_deepinfer_pin(self):
        self.assertEqual(provenance.EXPECTED_COMMIT, provenance.PINS["deepinfer"]["commit"])
        self.assertNotIn("deepinfer", provenance.EXPECTED_EXTRA_COMMITS)

    def test_manifest_ships_next_to_the_module(self):
        self.assertEqual(provenance.PINS_FILE, Path(provenance.__file__).with_name("pins.json"))
        self.assertTrue(provenance.PINS_FILE.is_file())

    def test_malformed_manifest_blocks_instead_of_falling_back(self):
        # A silent default would defeat the gate: missing/garbled pins must
        # surface as BLOCKED, never as a hard-coded commit.
        with tempfile.TemporaryDirectory() as raw:
            original = provenance.PINS_FILE
            for payload in ('{"deepinfer": {"repo": "x"}}', "{not json", '{"_only_comment": {}}'):
                with self.subTest(payload=payload):
                    bad = Path(raw) / "pins.json"
                    bad.write_text(payload, encoding="utf-8")
                    provenance.PINS_FILE = bad
                    try:
                        with self.assertRaises(provenance.SourceBlocked):
                            provenance.load_pins()
                    finally:
                        provenance.PINS_FILE = original

    def test_good_manifest_round_trips(self):
        with tempfile.TemporaryDirectory() as raw:
            original = provenance.PINS_FILE
            copy = Path(raw) / "pins.json"
            copy.write_text(json.dumps(provenance.PINS), encoding="utf-8")
            provenance.PINS_FILE = copy
            try:
                self.assertEqual(provenance.load_pins(), provenance.PINS)
            finally:
                provenance.PINS_FILE = original


class EvidencePageTests(unittest.TestCase):
    def test_committed_page_is_regenerated_with_pins_and_no_home_path(self):
        # The page is the published artifact: it must carry the manifest rows
        # and never a developer's home directory.
        page = Path(__file__).resolve().parents[1] / "docs/evidence.html"
        text = page.read_text(encoding="utf-8")
        self.assertNotIn("/home/", text)
        for name in provenance.PINS:
            self.assertIn(f"{name}&quot;: &quot;{provenance.PINS[name]['commit']}", text)

    def test_report_redacts_home_paths(self):
        from v41lab import report

        self.assertEqual(report._redact("at /home/someone/x/y"), "at ~/x/y")


if __name__ == "__main__":
    unittest.main()
