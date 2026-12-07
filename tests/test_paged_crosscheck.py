import unittest

from v41lab.paged_crosscheck import (
    CrossCheckError,
    paged_kv_slot,
    run_cpp_suites,
    slot_grid_checks,
    v41_slot,
)


class PagedCrosscheckTests(unittest.TestCase):
    def test_grid_all_agree(self):
        checks = slot_grid_checks()
        self.assertGreater(len(checks), 100)
        failed = [name for name, ok in checks if not ok]
        self.assertEqual(failed, [])

    def test_slot_formula_mirror(self):
        self.assertEqual(paged_kv_slot(7, 64, 5), 7 * 64 + 5)

    def test_v41_compressed_slot(self):
        # ratio=2: pos 0..127 live in compressed block 0 (tpb=64)
        self.assertEqual(v41_slot([7, 3], 0, 128, 2), 7 * 64)
        self.assertEqual(v41_slot([7, 3], 126, 128, 2), 7 * 64 + 63)
        self.assertEqual(v41_slot([7, 3], 128, 128, 2), 3 * 64)

    def test_rejects_bad_offset(self):
        with self.assertRaises(CrossCheckError):
            paged_kv_slot(0, 16, 16)

    def test_cpp_suites_skipped_when_absent(self):
        result = run_cpp_suites("/nonexistent/paged-kv")
        self.assertEqual(result["status"], "SKIPPED")


if __name__ == "__main__":
    unittest.main()
