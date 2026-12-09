import unittest

from generate_umay_chat_predictions import QWEN_4B_STOP_IDS
from run_umay_qwen_nf4_pair import MODE, QWEN_4B_MODEL, QWEN_4B_REVISION
from umay_natural_dev import MAX_NEW_TOKENS, packets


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


if __name__ == "__main__":
    unittest.main()
