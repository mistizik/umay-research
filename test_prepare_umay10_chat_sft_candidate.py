import unittest

from prepare_umay10_chat_sft_candidate import (
    SYSTEM_PROMPTS,
    normalize_messages,
    split_for_group,
    split_openassistant,
)


class Umay10ChatCandidateTests(unittest.TestCase):
    def test_replaces_source_system_with_one_umay_prompt(self):
        messages = [
            {"role": "system", "content": "Other model persona"},
            {"role": "user", "content": "Selam"},
            {"role": "assistant", "content": "Merhaba!"},
        ]
        result = normalize_messages(messages, "tr")
        self.assertEqual(result[0], {"role": "system", "content": SYSTEM_PROMPTS["tr"]})
        self.assertEqual([item["role"] for item in result], ["system", "user", "assistant"])

    def test_rejects_tool_turns_chain_of_thought_and_contact_patterns(self):
        for messages in (
            [{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}],
            [{"role": "user", "content": "x"}, {"role": "assistant", "content": "<think>secret</think>"}],
            [{"role": "user", "content": "Mail me a@sample.com"}, {"role": "assistant", "content": "ok"}],
        ):
            self.assertIsNone(normalize_messages(messages, "en"))

    def test_group_split_is_deterministic_and_openassistant_safety_uses_annotator_rate(self):
        self.assertEqual(split_for_group("topic-1"), split_for_group("topic-1"))
        clean = {"labels": {"toxicity": {"value": 0.49, "count": 2}}}
        flagged = {"labels": {"toxicity": {"value": 0.5, "count": 2}}}
        self.assertEqual(split_openassistant(clean, clean), [])
        self.assertEqual(split_openassistant(clean, flagged), ["toxicity"])


if __name__ == "__main__":
    unittest.main()
