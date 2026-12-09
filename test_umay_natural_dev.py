import json
from pathlib import Path
import tempfile
import unittest

from audit_umay_episode_groups import digest
from generate_umay_chat_predictions import QWEN_4B_STOP_IDS
from run_umay_qwen_nf4_pair import MODE, QWEN_4B_MODEL, QWEN_4B_REVISION
from umay_natural_dev import MAX_NEW_TOKENS, packets, rating_template, score_packet


class NaturalDevTest(unittest.TestCase):
    def test_packet_hides_arm_and_rejects_unmatched_provenance(self):
        case_id, input_sha, adapter_sha = "case-1", "a" * 64, "b" * 64
        cases = {case_id: {"messages": [{"role": "user", "content": "Merhaba"}],
                           "language": "tr", "skill": "clarification"}}
        gold = {case_id: {"criteria": [{"id": "c1"}], "reference": "Merhaba!"}}
        row = {"case_id": case_id, "model": QWEN_4B_MODEL, "revision": QWEN_4B_REVISION,
               "cases_sha256": input_sha, "inference_mode": MODE, "max_new_tokens": MAX_NEW_TOKENS,
               "disable_thinking": True, "do_sample": False, "chat_template_sha256": "c" * 64,
               "eos_token_ids": QWEN_4B_STOP_IDS,
               "runtime": {"torch": "test", "transformers": "test"}}
        replies = {"base": "Merhaba!", "adapted": "Selam!"}
        base = {case_id: {**row, "adapter_sha256": None, "output": replies["base"]}}
        adapted = {case_id: {**row, "adapter_sha256": adapter_sha, "output": replies["adapted"]}}

        review, key = packets(cases, gold, base, adapted, input_sha, adapter_sha)
        self.assertEqual(set(review[0]["answers"]), {"A", "B"})
        self.assertEqual(set(review[0]["answers"].values()), set(replies.values()))
        for label, arm in key[case_id].items():
            self.assertEqual(review[0]["answers"][label], replies[arm])
        self.assertNotIn("adapter_sha256", review[0])

        adapted[case_id]["chat_template_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "template differs"):
            packets(cases, gold, base, adapted, input_sha, adapter_sha)

    def test_score_unblinds_only_complete_ratings_from_the_correct_review(self):
        cases = {"tr": {"language": "tr", "skill": "rewrite"},
                 "en": {"language": "en", "skill": "rewrite"}}
        gold = {case: {"criteria": [{"id": "c1"}]} for case in cases}
        mapping = {"tr": {"A": "base", "B": "adapted"},
                   "en": {"A": "adapted", "B": "base"}}
        provenance = {"receipt_sha256": "a" * 64}
        with tempfile.TemporaryDirectory() as directory:
            packet = Path(directory)
            review = b"[]\n"
            (packet / "review.json").write_bytes(review)
            key = {"review_sha256": digest(review), "answers_by_case": mapping, **provenance,
                   "adapter_sha256": "b" * 64, "base_predictions_sha256": "c" * 64,
                   "adapted_predictions_sha256": "d" * 64}
            (packet / "answer-key.json").write_text(json.dumps(key), encoding="utf-8")
            ratings_path = packet / "ratings.json"
            ratings = rating_template(digest(review), gold)
            ratings_path.write_text(json.dumps(ratings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "human rating"):
                score_packet(packet, ratings_path, cases, gold, provenance)

            for answers in ratings["scores"].values():
                answers["A"]["c1"], answers["B"]["c1"] = 0, 1
            ratings_path.write_text(json.dumps(ratings), encoding="utf-8")
            result = score_packet(packet, ratings_path, cases, gold, provenance)
            self.assertEqual(result["by_language"]["tr"]["adapted_cases_passed"], 1)
            self.assertEqual(result["by_language"]["en"]["base_cases_passed"], 1)
            self.assertEqual(result["by_skill"]["rewrite"]["criteria_per_arm"], 2)
            self.assertEqual(result["by_skill"]["rewrite"]["tied_criteria"], 0)
            self.assertNotIn("answers_by_case", result)

            (packet / "review.json").write_bytes(b"[0]\n")
            with self.assertRaisesRegex(ValueError, "frozen review"):
                score_packet(packet, ratings_path, cases, gold, provenance)


if __name__ == "__main__":
    unittest.main()
