import unittest

from train_umay_12b_qlora import attention_mask, encode_pair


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


if __name__ == "__main__":
    unittest.main()
