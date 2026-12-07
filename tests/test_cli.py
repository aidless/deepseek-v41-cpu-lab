import contextlib
import io
import json
import unittest

from v41lab.cli import main


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = main(argv)
    return rc, out.getvalue()


class CliTests(unittest.TestCase):
    def test_kv_json(self):
        rc, out = run(["kv-layout", "--backtracking", "7"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["ring_tokens"], 135)
        self.assertEqual(data["state_slot_bytes"], 213888)

    def test_yoco_json(self):
        rc, out = run(["yoco", "--length", "16", "--keep", "5"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["compact"]["kept_positions"], [11, 12, 13, 14, 15])

    def test_selftest(self):
        rc, out = run(["selftest"])
        self.assertEqual(rc, 0)
        self.assertIn("selftest OK (42 checks)", out)
        self.assertEqual(out.count("PASS "), 42)

    def test_crosscheck_json(self):
        rc, out = run(["crosscheck"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["slot_failed"], [])
        self.assertEqual(data["cpp_suites"]["status"], "SKIPPED")

    def test_golden_blocked_exit3(self):
        rc, out = run(["golden", "--case", "kv_layout"])
        self.assertEqual(rc, 3)
        data = json.loads(out)
        self.assertEqual(data["status"], "BLOCKED")

    def test_golden_list(self):
        rc, out = run(["golden", "--list"])
        self.assertEqual(rc, 0)
        self.assertIn("kv_layout", json.loads(out))

    def test_sparse_cost_json(self):
        rc, out = run(["sparse-cost", "--lengths", "8192"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        row = data["rows"][0]
        self.assertEqual(row["dense_tflop"], 18.7)
        self.assertEqual(row["indexer_tflop"], 1.1)

    def test_sparse_cost_markdown(self):
        rc, out = run(["sparse-cost", "--format", "markdown"])
        self.assertEqual(rc, 0)
        self.assertIn("| 131072 |", out)

    def test_markdown(self):
        rc, out = run(["kv-layout", "--format", "markdown"])
        self.assertEqual(rc, 0)
        self.assertIn("| ring_tokens |", out)


if __name__ == "__main__":
    unittest.main()
