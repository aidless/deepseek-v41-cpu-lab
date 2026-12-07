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
        self.assertIn("selftest OK (20 checks)", out)
        self.assertEqual(out.count("PASS "), 20)

    def test_markdown(self):
        rc, out = run(["kv-layout", "--format", "markdown"])
        self.assertEqual(rc, 0)
        self.assertIn("| ring_tokens |", out)


if __name__ == "__main__":
    unittest.main()
