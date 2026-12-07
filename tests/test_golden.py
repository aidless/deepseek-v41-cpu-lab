import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from v41lab.golden import CASES, Probe, run_case


class GoldenTests(unittest.TestCase):
    def test_blocked_without_hardware(self):
        # This box has no SM100; the verdict must be BLOCKED, never PASS.
        with mock.patch("v41lab.golden._has_sm100", return_value=False):
            v = run_case("kv_layout", None)
        self.assertEqual(v.status, "BLOCKED")
        self.assertTrue(any("sm100" in r for r in v.blocked_reasons))

    def test_blocked_without_golden_file(self):
        with mock.patch("v41lab.golden._has_sm100", return_value=True), \
             mock.patch("v41lab.golden._has_nvcc", return_value=True):
            v = run_case("kv_layout", None)
        self.assertEqual(v.status, "BLOCKED")
        self.assertTrue(any("no golden file" in r for r in v.blocked_reasons))

    def test_pass_with_matching_golden(self):
        ref = CASES["kv_layout"].reference()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "golden.json"
            p.write_text(json.dumps(ref), encoding="utf-8")
            with mock.patch("v41lab.golden._has_sm100", return_value=True), \
                 mock.patch("v41lab.golden._has_nvcc", return_value=True):
                v = run_case("kv_layout", p)
        self.assertEqual(v.status, "PASS")
        self.assertTrue(all(ok for _, ok in v.checks))

    def test_fail_with_mismatched_golden(self):
        ref = CASES["kv_layout"].reference()
        ref["state_slot_bytes"] += 1
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "golden.json"
            p.write_text(json.dumps(ref), encoding="utf-8")
            with mock.patch("v41lab.golden._has_sm100", return_value=True), \
                 mock.patch("v41lab.golden._has_nvcc", return_value=True):
                v = run_case("kv_layout", p)
        self.assertEqual(v.status, "FAIL")

    def test_missing_file_is_blocked(self):
        with mock.patch("v41lab.golden._has_sm100", return_value=True), \
             mock.patch("v41lab.golden._has_nvcc", return_value=True):
            v = run_case("kv_layout", "/nonexistent/golden.json")
        self.assertEqual(v.status, "BLOCKED")


if __name__ == "__main__":
    unittest.main()
