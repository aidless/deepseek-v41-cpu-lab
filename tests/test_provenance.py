"""Tests for the source-drift gate. Every check is named and printed."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from v41lab import provenance

# CI sets this to the freshly-fetched pinned checkout; local runs default to
# the sibling research workspace when present.  Missing => tests skip, never
# silently pass: the CI job has an explicit "source present" assertion.
SOURCE = Path(
    os.environ.get(
        "V41LAB_DEEPINFER_SOURCE",
        "/home/liuzewen/dsh-workspace/notes/deepseek-ai-deep/repos/DeepInfer",
    )
)


def _copy_source(tmp: Path) -> Path:
    if not SOURCE.is_dir():
        import unittest
        raise unittest.SkipTest("DeepInfer checkout not present (CI)")
    # Copy only the four files we read; init a git repo so _head() works.
    dst = tmp / "DeepInfer"
    for rel in (
        "deepinfer/model_executor/layers/tilelang_ops/cache_common.py",
        "csrc/engine/input_metadata/prepare_tensor_input_v4.cpp",
        "deepinfer/worker/cache_engine.py",
        "deepinfer/structure_output/matcher.py",
        "deepinfer/model_executor/layers/tilelang_ops/random_sampling.py",
    ):
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SOURCE / rel, p)
    subprocess.run(["git", "init", "-q", str(dst)], check=True)
    subprocess.run(["git", "-C", str(dst), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(dst), "-c", "user.email=a@b", "-c", "user.name=a",
         "commit", "-qm", "fixture"],
        check=True,
    )
    head = subprocess.check_output(
        ["git", "-C", str(dst), "rev-parse", "HEAD"], text=True
    ).strip()
    return dst, head


class ProvenanceTests(unittest.TestCase):
    def test_real_source_passes(self):
        if not SOURCE.is_dir():
            self.skipTest("DeepInfer checkout not present")
        result = provenance.run(str(SOURCE))
        self.assertEqual(result["status"], "PASS", result["failed"])
        self.assertEqual(len(result["checks"]), 13)

    def test_missing_source_blocked(self):
        with self.assertRaises(provenance.SourceBlocked):
            provenance.run("/definitely/not/a/checkout")

    def test_mutated_byte_profile_drifts(self):
        with tempfile.TemporaryDirectory() as raw:
            dst, head = _copy_source(Path(raw))
            p = dst / "deepinfer/model_executor/layers/tilelang_ops/cache_common.py"
            p.write_text(p.read_text().replace(
                'quantized_elements=512,\n    elements_per_sf=32,\n    do_cast=True,\n    sf_format="ue8m0",\n    note="V41, main/swa kv.",',
                'quantized_elements=256,\n    elements_per_sf=32,\n    do_cast=True,\n    sf_format="ue8m0",\n    note="V41, main/swa kv.",',
            ))
            result = provenance.run(str(dst), head)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("bytes.v41", result["failed"])

    def test_mutated_guard_drifts(self):
        with tempfile.TemporaryDirectory() as raw:
            dst, head = _copy_source(Path(raw))
            p = dst / "csrc/engine/input_metadata/prepare_tensor_input_v4.cpp"
            p.write_text(p.read_text().replace("block_size % n, 0", "block_size % n, 1"))
            result = provenance.run(str(dst), head)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("guard.block_divisible_by_ratio", result["failed"])

    def test_mutated_align_formula_drifts(self):
        with tempfile.TemporaryDirectory() as raw:
            dst, head = _copy_source(Path(raw))
            p = dst / "deepinfer/worker/cache_engine.py"
            p.write_text(p.read_text().replace(
                "return (numerator + denominator * alignment - 1) // (denominator * alignment) * alignment",
                "return (numerator + denominator * alignment) // (denominator * alignment) * alignment",
            ))
            result = provenance.run(str(dst), head)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("state.align_formula", result["failed"])

    def test_mutated_fork_copy_drifts(self):
        with tempfile.TemporaryDirectory() as raw:
            dst, head = _copy_source(Path(raw))
            p = dst / "deepinfer/structure_output/matcher.py"
            p.write_text(p.read_text().replace(
                "        ret.aborted_msg = self.aborted_msg\n        return ret",
                "        ret.aborted_msg = self.aborted_msg\n        ret.trigger_progress = self.trigger_progress\n        return ret",
            ))
            result = provenance.run(str(dst), head)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("fork.progress_dropped", result["failed"])

    def test_wrong_commit_drifts(self):
        if not SOURCE.is_dir():
            self.skipTest("DeepInfer checkout not present")
        result = provenance.run(str(SOURCE), "0" * 40)
        self.assertEqual(result["status"], "DRIFT")
        self.assertIn("commit.pinned", result["failed"])


if __name__ == "__main__":
    unittest.main()
