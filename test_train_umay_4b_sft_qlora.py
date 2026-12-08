import unittest

from train_umay_4b_sft_qlora import encode_conversation, ids


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        rendered = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n"
        return [ord(char) for char in rendered] if tokenize else rendered

    def __call__(self, rendered, add_special_tokens, return_offsets_mapping):
        return {
            "input_ids": [ord(char) for char in rendered],
            "offset_mapping": [(i, i + 1) for i in range(len(rendered))],
        }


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
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        example = encode_conversation(messages, tokenizer, 1000)
        supervised = [token for token, label in zip(example["input_ids"], example["labels"]) if label != -100]
        self.assertEqual(supervised, [ord(char) for char in "a1<|im_end|>a2<|im_end|>"])
        self.assertEqual(example["input_ids"], [ord(char) for char in rendered])

    def test_truncation_keeps_only_supervised_tokens_inside_limit(self):
        messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "answer"},
        ]
        tokenizer = FakeTokenizer()
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        limit = rendered.index("answer") + 3
        example = encode_conversation(messages, tokenizer, limit)
        self.assertEqual(len(example["input_ids"]), limit)
        self.assertEqual([x for x in example["labels"] if x != -100], [ord("a"), ord("n"), ord("s")])


if __name__ == "__main__":
    unittest.main()
