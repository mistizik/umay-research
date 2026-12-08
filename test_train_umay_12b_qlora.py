import unittest

from train_umay_12b_qlora import attention_mask, encode_conversation, encode_pair


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        tokens = []
        for message in messages:
            tokens.extend(([10] if message["role"] == "user" else [20]))
            tokens.extend(ord(char) for char in message["content"])
            tokens.append(2)
        if add_generation_prompt:
            tokens.append(20)
        return tokens


class Umay12BQloraPreparationTests(unittest.TestCase):
    def test_masks_prompt_but_keeps_assistant_eos(self):
        ids, labels = encode_pair([1, 2], [1, 2, 9, 3], 8)
        self.assertEqual(ids, [1, 2, 9, 3])
        self.assertEqual(labels, [-100, -100, 9, 3])

    def test_rejects_template_that_does_not_preserve_prompt_prefix(self):
        with self.assertRaisesRegex(ValueError, "chat template changed"):
            encode_pair([1, 2], [1, 7, 2, 3], 8)

    def test_attention_mask_uses_lengths_so_eos_is_not_treated_as_padding(self):
        self.assertEqual(attention_mask([2, 3], 3), [[1, 1, 0], [1, 1, 1]])

    def test_multiturn_masks_user_text_and_keeps_each_assistant_turn(self):
        messages = [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": "C"},
            {"role": "assistant", "content": "D"},
        ]
        ids, labels = encode_conversation(messages, FakeTokenizer(), 64)
        self.assertEqual(len(ids), len(labels))
        self.assertNotIn(65, [value for value in labels if value != -100])
        self.assertNotIn(67, [value for value in labels if value != -100])
        self.assertIn(66, labels)
        self.assertIn(68, labels)
        self.assertEqual(labels.count(2), 2)

    def test_multiturn_truncation_without_assistant_target_is_skipped(self):
        messages = [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
        ]
        self.assertIsNone(encode_conversation(messages, FakeTokenizer(), 2))


if __name__ == "__main__":
    unittest.main()
