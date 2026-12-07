import unittest

from v41lab.sparse_cost import CostError, ModelShape, check_against_report, cost_table


class SparseCostTests(unittest.TestCase):
    def test_report_golden_values(self):
        results = check_against_report()
        self.assertEqual(len(results), 15)
        failed = [name for name, ok in results if not ok]
        self.assertEqual(failed, [])

    def test_short_sequence_clamps_topk(self):
        row = cost_table(1024)
        self.assertEqual(row["keys_per_query_sparse"], 1024)
        self.assertEqual(row["dense_tflop"], row["sparse_tflop"])

    def test_indexer_dominates_at_131k(self):
        self.assertTrue(cost_table(131072)["indexer_dominates"])
        self.assertFalse(cost_table(8192)["indexer_dominates"])

    def test_mqa_absorbed_dims(self):
        shape = ModelShape()
        self.assertEqual(shape.head_dim_k, 576)
        self.assertEqual(shape.head_dim_v, 512)

    def test_rejects_zero_length(self):
        with self.assertRaises(CostError):
            cost_table(0)

    def test_rejects_bad_shape(self):
        with self.assertRaises(CostError):
            cost_table(8192, ModelShape(index_topk=0))

    def test_custom_topk_changes_sparse_only(self):
        base = cost_table(32768)
        custom = cost_table(32768, ModelShape(index_topk=4096))
        self.assertEqual(base["indexer_tflop"], custom["indexer_tflop"])
        self.assertGreater(custom["sparse_tflop"], base["sparse_tflop"])


if __name__ == "__main__":
    unittest.main()
