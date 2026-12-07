"""RED tests for extending the drift gate to V3.2 sparse kernels + DFlash sampler.

Run with:
    PYTHONPATH=.:tests python3 -m unittest test_provenance_extra -v
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from v41lab import provenance

WORKSPACE = Path("/home/liuzewen/dsh-workspace")
DEEPINFER = Path(os.environ.get("V41LAB_DEEPINFER_SOURCE", WORKSPACE / "notes/deepseek-ai-deep/repos/DeepInfer"))
FLASHMLA = Path(os.environ.get("V41LAB_FLASHMLA_SOURCE", WORKSPACE / ".agent-memory/assets/notes/deepseek-ai-deep/pr-audit/FlashMLA-pr98"))
DEEPGEMM = Path(os.environ.get("V41LAB_DEEPGEMM_SOURCE", WORKSPACE / ".agent-memory/assets/notes/deepseek-ai-deep/pr-audit/DeepGEMM-pr200"))
V32 = Path(os.environ.get("V41LAB_V32_SOURCE", WORKSPACE / "notes/deepseek-ai-deep/repos/DeepSeek-V3.2-Exp"))

# In CI the workflow sets V41LAB_REQUIRE_SOURCES=1: a missing checkout is then a
# hard failure, never a silent skip (a skip here would hide a broken pipeline).
REQUIRED = os.environ.get("V41LAB_REQUIRE_SOURCES") == "1"

# Expectations come from the manifest, not from copies of it: a test that restates
# the pins cannot notice the manifest moving.
EXPECTED = {name: entry["commit"] for name, entry in provenance.PINS.items()}


def extras() -> dict[str, str]:
    return {
        "flashmla": str(FLASHMLA),
        "deepgemm": str(DEEPGEMM),
        "v32": str(V32),
    }


def git_init(dst: Path) -> str:
    subprocess.run(["git", "init", "-q", str(dst)], check=True)
    subprocess.run(["git", "-C", str(dst), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(dst), "-c", "user.email=a@b", "-c", "user.name=a",
         "commit", "-qm", "fixture"], check=True,
    )
    return subprocess.check_output(
        ["git", "-C", str(dst), "rev-parse", "HEAD"], text=True
    ).strip()


def copy_tree(src: Path, dst: Path, rels: tuple[str, ...]) -> None:
    for rel in rels:
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, p)


class ExtraProvenanceTests(unittest.TestCase):
    def setUp(self):
        for name, path in (
            ("DeepInfer", DEEPINFER), ("FlashMLA", FLASHMLA),
            ("DeepGEMM", DEEPGEMM), ("V3.2", V32),
        ):
            if not path.is_dir():
                if REQUIRED:
                    self.fail(f"{name} checkout missing but V41LAB_REQUIRE_SOURCES=1")
                self.skipTest(f"{name} checkout not present")

    def test_all_four_sources_pass(self):
        result = provenance.run(str(DEEPINFER), EXPECTED["deepinfer"], extras())
        self.assertEqual(result["status"], "PASS", result["failed"])
        self.assertEqual(result["skipped_sources"], [])
        names = {c["name"] for c in result["checks"]}
        for n in (
            "v32.n_heads", "v32.index_topk",
            "flashmla.b_topk", "flashmla.decode_topk_block",
            "flashmla.prefill_align", "flashmla.decode_align",
            "flashmla.sparse_causal_false", "flashmla.num_topk_blocks",
            "deepgemm.dense_logits_full", "deepgemm.paged_logits_full",
            "dflash.p_star", "dflash.accepted", "dflash.heights",
        ):
            self.assertIn(n, names)
        # 27 formula checks + one revision check per optional source.
        commits = {n for n in names if n.startswith("commit.")}
        self.assertEqual(commits, {"commit.flashmla", "commit.deepgemm", "commit.v32"})
        self.assertEqual(len(result["checks"]), 30)

    def test_mutate_v32_index_topk_drifts(self):
        with tempfile.TemporaryDirectory() as raw:
            dst = Path(raw) / "v32"
            copy_tree(V32, dst, ("inference/config_671B_v3.2.json",))
            head = git_init(dst)
            p = dst / "inference/config_671B_v3.2.json"
            p.write_text(p.read_text().replace('"index_topk": 2048', '"index_topk": 1024'))
            ex = extras(); ex["v32"] = str(dst)
            result = provenance.run(str(DEEPINFER), EXPECTED["deepinfer"], ex)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("v32.index_topk", result["failed"])

    def test_mutate_flashmla_topk_align_drifts(self):
        with tempfile.TemporaryDirectory() as raw:
            dst = Path(raw) / "flashmla"
            copy_tree(FLASHMLA, dst, (
                "csrc/sm90/prefill/sparse/fwd.cu",
                "csrc/sm90/decode/sparse_fp8/components/config.h",
                "csrc/sm90/decode/sparse_fp8/splitkv_mla.cu",
                "flash_mla/flash_mla_interface.py",
            ))
            head = git_init(dst)
            p = dst / "csrc/sm90/prefill/sparse/fwd.cu"
            p.write_text(p.read_text().replace("params.topk % (2*B_TOPK) == 0", "params.topk % B_TOPK == 0"))
            ex = extras(); ex["flashmla"] = str(dst)
            result = provenance.run(str(DEEPINFER), EXPECTED["deepinfer"], ex)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("flashmla.prefill_align", result["failed"])

    def test_mutate_dflash_p_star_drifts(self):
        with tempfile.TemporaryDirectory() as raw:
            dst = Path(raw) / "DeepInfer"
            rels = (
                "deepinfer/model_executor/layers/tilelang_ops/cache_common.py",
                "csrc/engine/input_metadata/prepare_tensor_input_v4.cpp",
                "deepinfer/worker/cache_engine.py",
                "deepinfer/structure_output/matcher.py",
                "deepinfer/model_executor/layers/tilelang_ops/random_sampling.py",
            )
            copy_tree(DEEPINFER, dst, rels)
            head = git_init(dst)
            p = dst / "deepinfer/model_executor/layers/tilelang_ops/random_sampling.py"
            p.write_text(p.read_text().replace("p_star = zq * torch.where", "p_star = zp * torch.where"))
            ex = extras()
            result = provenance.run(str(dst), head, ex)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("dflash.p_star", result["failed"])

    def test_wrong_extra_revision_drifts(self):
        """An extra checkout at another revision must fail, not pass quietly."""
        with tempfile.TemporaryDirectory() as raw:
            dst = Path(raw) / "flashmla"
            copy_tree(FLASHMLA, dst, (
                "csrc/sm90/prefill/sparse/fwd.cu",
                "csrc/sm90/decode/sparse_fp8/components/config.h",
                "csrc/sm90/decode/sparse_fp8/splitkv_mla.cu",
                "flash_mla/flash_mla_interface.py",
            ))
            git_init(dst)  # a fresh commit: not the pinned PR head
            ex = extras(); ex["flashmla"] = str(dst)
            result = provenance.run(str(DEEPINFER), EXPECTED["deepinfer"], ex)
            self.assertEqual(result["status"], "DRIFT")
            self.assertIn("commit.flashmla", result["failed"])

    def test_unknown_extra_source_drifts(self):
        """A misspelled source name would otherwise drop its checks silently."""
        ex = extras(); ex["flashmlaa"] = str(FLASHMLA)
        result = provenance.run(str(DEEPINFER), EXPECTED["deepinfer"], ex)
        self.assertEqual(result["status"], "DRIFT")
        self.assertIn("source.flashmlaa", result["failed"])

    def test_missing_optional_source_is_skipped_not_silent(self):
        ex = extras(); ex["flashmla"] = "/nonexistent/flashmla"
        result = provenance.run(str(DEEPINFER), EXPECTED["deepinfer"], ex)
        self.assertEqual(result["status"], "PASS")
        self.assertIn("flashmla=/nonexistent/flashmla", result.get("skipped_sources", []))


if __name__ == "__main__":
    unittest.main()
