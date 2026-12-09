from collections import Counter
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from plan_original_train_batch import DOMAINS, PHASE, SKILLS, encode, plan


SCRIPT = Path(__file__).with_name("plan_original_train_batch.py").resolve()


class OriginalTrainPlanTest(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), "--batch-id", "test-batch", *map(str, args)],
                              capture_output=True)

    def test_balanced_matrix_and_private_brief_only(self):
        rows = plan("test-batch")
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({row["group_id"] for row in rows}), 48)
        self.assertEqual(Counter(row["language"] for row in rows), {"tr": 32, "en": 16})
        self.assertEqual(sum(row["user_turns"] == 2 for row in rows), 16)
        for domain in DOMAINS:
            domain_rows = [row for row in rows if row["domain_family"] == domain]
            self.assertEqual({row["task_family"] for row in domain_rows}, set(SKILLS))
            self.assertEqual(Counter(row["language"] for row in domain_rows), {"tr": 4, "en": 2})
            self.assertEqual({row["language"] for row in domain_rows if row["user_turns"] == 2}, {"tr", "en"})
        for skill in SKILLS:
            skill_rows = [row for row in rows if row["task_family"] == skill]
            self.assertEqual({row["language"] for row in skill_rows}, {"tr", "en"})
            self.assertEqual({row["user_turns"] for row in skill_rows}, {1, 2})
        for row in rows:
            self.assertEqual(set(row), {"phase", "split", "group_id", "episode_id", "scenario_id", "domain_family",
                                        "task_family", "language", "interaction", "user_turns", "constraints"})
            self.assertEqual((row["phase"], row["split"]), (PHASE, "train"))
            self.assertEqual(row["episode_id"], row["group_id"] + ".e1")
            self.assertEqual(row["scenario_id"], row["group_id"] + ".s1")
            self.assertEqual(row["interaction"], "multi_turn" if row["user_turns"] == 2 else "single_turn")

    def test_stable_bytes_and_new_id_space(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, encode(plan("test-batch")))
        self.assertEqual(json.loads(result.stderr)["plan_sha256"], hashlib.sha256(result.stdout).hexdigest())
        # Keep both authoring halves aligned to the already assigned v1 slot matrix.
        broad = plan("broad-a1")
        for index, expected in ((0, ("public_culture", "clarification", "en", 2)),
                                (23, ("craft", "constraint_transformation", "tr", 1)),
                                (24, ("gardening", "multi_step_planning", "tr", 1)),
                                (47, ("learning", "clarification", "tr", 2))):
            row = broad[index]
            self.assertEqual(row["group_id"], f"umay-original-train-v1-broad-a1-{index+1:02d}")
            self.assertEqual(tuple(row[key] for key in ("domain_family", "task_family", "language", "user_turns")), expected)
        self.assertTrue({row["group_id"] for row in plan("test-batch")}.isdisjoint(
            row["group_id"] for row in plan("another-batch")))
        for invalid in ("ab", "upperA", "..", "some/path", "bad-", "u" * 33):
            with self.assertRaises(ValueError):
                plan(invalid)
        self.assertEqual(self.run_cli("--locked-test", "not-an-input").returncode, 2)

    def test_only_new_private_file_outside_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            dest = root / "plan.jsonl"
            result = self.run_cli("--output", dest)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, b"")
            self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o600)
            self.assertEqual(dest.read_bytes(), encode(plan("test-batch")))
            self.assertEqual(self.run_cli("--output", dest).returncode, 2)
            self.assertEqual(dest.read_bytes(), encode(plan("test-batch")))
            repo = root / "worktree"
            repo.mkdir(mode=0o700)
            (repo / ".git").touch()
            public = root / "public"
            public.mkdir()
            public.chmod(0o755)
            alias = root / "alias"
            alias.symlink_to(root, target_is_directory=True)
            future = root / "future.jsonl"
            broken = root / "broken.jsonl"
            broken.symlink_to(future)
            for denied in (repo / "briefs.jsonl", public / "briefs.jsonl", alias / "briefs.jsonl",
                           broken, Path("relative.jsonl"), root / "non-jsonl"):
                self.assertEqual(self.run_cli("--output", denied).returncode, 2)
            self.assertFalse(future.exists())
            self.assertEqual(list(public.iterdir()), [])
            self.assertFalse((repo / "briefs.jsonl").exists())
            self.assertFalse((root / "briefs.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
