import json
import unittest

from v41lab.cli import main
from v41lab.so_fork import (
    PROGRESS_FIELDS,
    SoMatcherState,
    copy_with_state,
    copy_without_status,
    fork,
    rollback_exceeds_history,
)


class SoForkTests(unittest.TestCase):
    def _parent(self) -> SoMatcherState:
        return SoMatcherState(
            grammar=("json",),
            eos_token_id=99,
            mask_after_eos=(1, 1, 1),
            trigger_tokens=(7, 8),
            bound_token_id=42,
            trigger_progress=2,
            progress_history=[0, 1, 2],
            tokens_in_matcher=5,
            tokens_after_bound=3,
        )

    def test_definitions_kept(self):
        child, report = fork(self._parent())
        self.assertTrue(all(report["definition_fields_kept"].values()))

    def test_progress_reset(self):
        child, report = fork(self._parent())
        for f, changed in report["progress_fields_reset"].items():
            if f == "tokens_after_eos":
                continue  # parent has default -1, child too: no visible change
            self.assertTrue(changed, f)
        self.assertEqual(child.trigger_progress, 0)
        self.assertEqual(child.tokens_in_matcher, 0)
        self.assertEqual(child.tokens_after_bound, -1)
        self.assertEqual(child.progress_history, [])

    def test_rollback_exceeds_empty_history(self):
        child, _ = fork(self._parent())
        self.assertTrue(rollback_exceeds_history(child, 2))

    def test_copy_with_state_preserves_everything(self):
        fixed = copy_with_state(self._parent())
        self.assertEqual(fixed.trigger_progress, 2)
        self.assertEqual(fixed.progress_history, [0, 1, 2])
        self.assertEqual(fixed.tokens_in_matcher, 5)

    def test_no_prefix_replay(self):
        _, report = fork(self._parent())
        self.assertFalse(report["prefix_replayed"])

    def test_progress_field_set(self):
        self.assertEqual(
            set(PROGRESS_FIELDS),
            {"trigger_progress", "progress_history", "tokens_in_matcher",
             "tokens_after_eos", "tokens_after_bound"},
        )


class SoForkCliTests(unittest.TestCase):
    def test_cli_json_shape(self):
        import contextlib
        import io

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["so-fork", "--trigger-progress", "2"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["parent"]["trigger_progress"], 2)
        self.assertEqual(data["child"]["trigger_progress"], 0)
        self.assertTrue(data["rollback_exceeds_history"])
        self.assertFalse(data["prefix_replayed"])


if __name__ == "__main__":
    unittest.main()
