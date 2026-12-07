import unittest

from v41lab.kv_layout import (
    BYTES_PER_TOKEN,
    LayoutError,
    align_up,
    build_layout,
    paged_block_bytes,
    state_slot_bytes,
    swa_ring_tokens,
)


class KvLayoutTests(unittest.TestCase):
    def test_byte_profiles(self):
        self.assertEqual(BYTES_PER_TOKEN["v41"], 528)
        self.assertEqual(BYTES_PER_TOKEN["v41_fp4"], 288)
        self.assertEqual(BYTES_PER_TOKEN["index_fp4"], 68)

    def test_align(self):
        self.assertEqual(align_up(0, 32), 0)
        self.assertEqual(align_up(1, 32), 32)
        self.assertEqual(align_up(71280, 32), 71296)

    def test_ring(self):
        self.assertEqual(swa_ring_tokens(128, 7), 135)
        with self.assertRaises(LayoutError):
            swa_ring_tokens(0, 7)

    def test_state_slot(self):
        self.assertEqual(state_slot_bytes(3, 128, 7), 213888)

    def test_paged_block_ratio_two(self):
        self.assertEqual(paged_block_bytes(4, 128, 2), 135168)

    def test_paged_block_ratio_one(self):
        self.assertEqual(paged_block_bytes(4, 128, 1), 270336)

    def test_paged_block_rejects_non_divisible(self):
        with self.assertRaises(LayoutError):
            paged_block_bytes(1, 128, 3)

    def test_build_layout(self):
        layout = build_layout(backtracking=7)
        self.assertEqual(layout.ring_tokens, 135)
        self.assertEqual(layout.state_slot_bytes, 213888)
        self.assertIn("paged_block_bytes", layout.to_dict())


if __name__ == "__main__":
    unittest.main()
