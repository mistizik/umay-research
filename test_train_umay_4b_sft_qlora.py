import unittest

from train_umay_4b_sft_qlora import encode_conversation, ids


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        tokens = []
        for message in messages:
            tokens.extend([10 if message["role"] == "user" else 20])
            tokens.extend(ord(char) for char in message["content"])
            tokens.append(11)
        if add_generation_prompt:
            tokens.append(20)
        return tokens


class ConversationEncodingTests(unittest.TestCase):
    def test_fast_tokenizer_encoding_returns_its_id_list(self):
        class Encoding:
            ids = [1, 2, 3]

        self.assertEqual(ids(Encoding()), [1, 2, 3])

    def test_only_assistant_turns_are_supervised(self):
        messages = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
        tokenizer = FakeTokenizer()
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        example = encode_conversation(messages, tokenizer, 100)
        supervised = [token for token, label in zip(full, example["labels"]) if label != -100]
        self.assertEqual(supervised, [ord("a"), ord("1"), 11, ord("a"), ord("2"), 11])

    def test_truncation_keeps_only_supervised_tokens_inside_limit(self):
        messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "answer"},
        ]
        example = encode_conversation(messages, FakeTokenizer(), 7)
        self.assertEqual(len(example["input_ids"]), 7)
        self.assertEqual(example["labels"], [-100, -100, -100, -100, ord("a"), ord("n"), ord("s")])


if __name__ == "__main__":
    unittest.main()
