import unittest

from v41lab.yoco import YocoError, compact_cp_rows, compact_plan, mask_visibility


class YocoTests(unittest.TestCase):
    def test_mask_head_empty(self):
        self.assertIsNone(mask_visibility(16, 4, 6, 0))

    def test_mask_tail(self):
        self.assertEqual(mask_visibility(16, 4, 6, 15), (12, 16))

    def test_mask_without_keep(self):
        self.assertEqual(mask_visibility(16, 4, 16, 15), (12, 16))

    def test_mask_rejects_bad_position(self):
        with self.assertRaises(YocoError):
            mask_visibility(16, 4, 6, 16)

    def test_compact_tail(self):
        self.assertEqual(
            compact_plan(16, 5).kept_positions, tuple(range(11, 16))
        )

    def test_compact_chunk_guard(self):
        self.assertEqual(compact_plan(40, 5, 16, 4).kept_positions, (19,))

    def test_compact_final_chunk(self):
        self.assertEqual(
            compact_plan(40, 5, 24, 16).kept_positions, tuple(range(35, 40))
        )

    def test_compact_rejects_bad_chunk(self):
        with self.assertRaises(YocoError):
            compact_plan(16, 5, 10, 10)

    def test_cp_rows(self):
        self.assertEqual(compact_cp_rows(5, 2)["padded_per_rank"], 4)
        self.assertEqual(compact_cp_rows(5, 1)["padded_per_rank"], 6)
        self.assertEqual(compact_cp_rows(5, 2)["total_rows"], 8)


if __name__ == "__main__":
    unittest.main()
