import json
import re
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import prepare_workshop_stock_candidate as w


class CandidateTests(unittest.TestCase):
    def test_distribution_and_leakage_boundaries(self):
        train, dev = w.build("train"), w.build("validation")
        for rows, size, counts in ((train, 240, (160, 80)), (dev, 48, (32, 16))):
            self.assertEqual(len(rows), size)
            self.assertEqual(Counter(r["language"] for r in rows), dict(zip(("tr", "en"), counts)))
            self.assertEqual(Counter(r["family"] for r in rows), {k: size // 3 for k in w.FAMILIES})
            self.assertEqual(len({r["id"] for r in rows}), size)
            self.assertEqual(len({r["messages"][0]["content"] for r in rows}), size)
        for key in ("id", "template_id", "scenario_id"):
            self.assertTrue({r[key] for r in train}.isdisjoint(r[key] for r in dev))
        tr_prompts = {" ".join(r["messages"][0]["content"].casefold().split()) for r in train}
        self.assertTrue(tr_prompts.isdisjoint(" ".join(r["messages"][0]["content"].casefold().split()) for r in dev))

    def test_all_labels_from_visible_content(self):
        for split in ("train", "validation"):
            zeros = set()
            for r in w.build(split):
                user, assistant = r["messages"]
                self.assertEqual([user["role"], assistant["role"]], ["user", "assistant"])
                card, query = user["content"].split("\n\n")
                answer = assistant["content"]
                if r["family"] == "lookup":
                    match = (re.search(r"\b[KV]-\d{3}\b", card) if any(k in query.casefold()
                             for k in ("kod", "code", "identifier")) else re.search(r"\b[KV]\d-\d{2}\b", card))
                    self.assertIsNotNone(match)
                    self.assertEqual(answer, match.group(0))
                elif r["family"] == "remaining":
                    available = int(re.search(r"(?:Eldeki adet: |Quantity on hand: |Mevcut: |Available: )(\d+)", card)[1])
                    removed = int(re.search(r"\d+", query)[0])
                    self.assertGreaterEqual(available, removed)
                    self.assertEqual(answer, str(available - removed))
                    if answer == "0":
                        zeros.add(r["language"])
                else:
                    requested = [word for word in w.MISSING[r["language"]] if word in query.casefold()]
                    self.assertEqual(len(requested), 1)
                    self.assertNotIn(requested[0], card.casefold())
                    self.assertEqual(answer, w.ABSENT[r["language"]])
            self.assertEqual(zeros, {"en", "tr"})

    def test_all_four_english_removal_templates_inflect_one_and_many(self):
        for split in w.SIZES:
            for template in w.QUESTIONS[split, "en"][1]:
                one = w.format_question(template, {"used": 1}, "")
                two = w.format_question(template, {"used": 2}, "")
                self.assertRegex(one, r"\b1 (?:part|unit)\b")
                self.assertRegex(two, r"\b2 (?:parts|units)\b")
            self.assertTrue(any(r["family"] == "remaining" and r["language"] == "en" and
                                re.search(r"\b1 (?:part|unit)\b", r["messages"][0]["content"].split("\n\n")[-1])
                                for r in w.build(split)))

    def test_hashes_review_queue_and_reproducibility(self):
        files = w.candidates()
        self.assertEqual(files, w.candidates())
        m = json.loads(files["manifest.json"])
        self.assertEqual(m["status"], w.STATUS)
        self.assertEqual(m["human_quality_review"], "pending")
        self.assertEqual(m["external_sources"], [])
        self.assertEqual(m["generator_sha256"], w.digest(Path(w.__file__).read_bytes()))
        for name, data in m["outputs"].items():
            self.assertEqual(data, {"bytes": len(files[name]), "sha256": w.digest(files[name])})
        review = [json.loads(line) for line in files["human_review.jsonl"].splitlines()]
        self.assertEqual(len(review), 12)
        self.assertEqual(len({(r["split"], r["family"], r["language"]) for r in review}), 12)
        for r in review:
            self.assertEqual(r["decision"], "pending")

    def test_existing_output_and_git_not_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            out = parent / "candidate"
            w.main(["--output", str(out)])
            self.assertEqual((out / "train.jsonl").read_bytes(), w.jsonlines(w.build("train")))
            with self.assertRaises(FileExistsError):
                w.main(["--output", str(out)])
            subprocess.run(["git", "init", "-q", str(parent)], check=True)
            with self.assertRaises(SystemExit):
                w.main(["--output", str(parent / "new")])
            self.assertFalse((parent / "new").exists())
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            repo, linked = parent / "repo", parent / "linked"
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            linked.mkdir()
            (linked / ".git").write_text(f"gitdir: {repo / '.git'}\\n")
            with self.assertRaises(SystemExit):
                w.main(["--output", str(linked / "new")])
            self.assertFalse((linked / "new").exists())


if __name__ == "__main__":
    unittest.main()
