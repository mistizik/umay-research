from collections import Counter
import json
from pathlib import Path
import stat
import tempfile
import unittest

from audit_umay_episode_groups import AuditError, digest
from prepare_natural72_pilot import SOURCE_SCHEMA, STATUS, materialize


def jsonl(rows):
    return b"".join((json.dumps(row) + "\n").encode() for row in rows)


class Natural72PilotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "train-source"
        self.source.mkdir()
        self.rows = []
        for language, count in (("tr", 48), ("en", 24)):
            for index in range(count):
                name = f"{language}-{index}"
                messages = [{"role": "user", "content": f"Question {name}"},
                            {"role": "assistant", "content": f"Answer {name}"}]
                if index % 3 == 0:
                    messages += [{"role": "user", "content": f"Follow-up {name}"},
                                 {"role": "assistant", "content": f"Resolution {name}"}]
                self.rows.append({"episode_id": f"{name}.e", "group_id": f"{name}.g", "scenario_id": f"{name}.s",
                                  "language": language, "split": "train", "source_id": "original", "task_family": "qa",
                                  "messages": messages})
        self.queue = self.rows[:8] + self.rows[48:52]

    def write_source(self):
        manifest = {"schema": SOURCE_SCHEMA, "status": "pending_human_review_not_admitted", "cohort_role": "TRAIN_ONLY",
                    "human_quality_review": "pending", "training_permission": False, "publication_permission": False,
                    "files": {}}
        for name, rows in (("train.jsonl", self.rows), ("review-queue.jsonl", self.queue)):
            raw = jsonl(rows)
            (self.source / name).write_bytes(raw)
            manifest["files"][name] = {"sha256": digest(raw), "bytes": len(raw)}
        raw = json.dumps(manifest).encode()
        (self.source / "manifest.json").write_bytes(raw)
        return digest(raw)

    def test_exact_source_rows_private_output_and_reproducible_selection(self):
        source_sha = self.write_source()
        first, second = self.root / "first", self.root / "second"
        summary = materialize(self.source, source_sha, first)
        self.assertEqual(materialize(self.source, source_sha, second), summary)
        self.assertEqual(summary["status"], STATUS)
        self.assertEqual(stat.S_IMODE(first.stat().st_mode), 0o700)
        original = set((self.source / "train.jsonl").read_bytes().splitlines())
        split_groups = []
        for name, coverage in (("train", {"tr": 16, "en": 8}), ("monitor", {"tr": 4, "en": 4})):
            content = (first / (name + ".jsonl")).read_bytes()
            self.assertEqual(content, (second / (name + ".jsonl")).read_bytes())
            self.assertTrue(set(content.splitlines()) <= original)
            rows = [json.loads(line) for line in content.splitlines()]
            self.assertEqual(Counter(row["language"] for row in rows), coverage)
            split_groups.append({row["group_id"] for row in rows})
        self.assertTrue(split_groups[0].isdisjoint(split_groups[1]))
        self.assertEqual(set(p.name for p in first.iterdir()), {"train.jsonl", "monitor.jsonl", "human_review.jsonl", "manifest.json"})
        self.assertTrue(all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in first.iterdir()))
        self.assertEqual((first / "human_review.jsonl").read_bytes(),
                         jsonl({"episode_id": row["episode_id"]} for row in self.queue))
        self.assertEqual(summary["manifest_sha256"], digest((first / "manifest.json").read_bytes()))
        with self.assertRaises(FileExistsError):
            materialize(self.source, source_sha, first)

    def test_hash_mismatch_or_group_collision_writes_nothing(self):
        source_sha = self.write_source()
        output = self.root / "new-pilot"
        for file in ("manifest.json", "train.jsonl", "review-queue.jsonl"):
            with self.subTest(file=file):
                path = self.source / file
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(AuditError, "digest or size mismatch"):
                    materialize(self.source, source_sha, output)
                self.assertFalse(output.exists())
                path.write_bytes(original)
        self.rows[-1]["group_id"] = self.rows[0]["group_id"]
        with self.assertRaisesRegex(AuditError, "duplicate source episode, group"):
            materialize(self.source, self.write_source(), output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
