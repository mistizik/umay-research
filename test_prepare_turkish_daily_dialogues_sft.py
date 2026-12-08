import unittest

from prepare_turkish_daily_dialogues_sft import privacy_flags, validate_dialogue


def row(messages=None):
    return {
        "conversation_id": "fixture-1",
        "topic": "fixture",
        "formality": "polite",
        "turn_count": 4,
        "split": "train",
        "synthetic": True,
        "source": {"type": "synthetic", "external_sources": False, "scenario_family": 1},
        "messages": messages or [
            {"role": "user", "content": "İlk soru."},
            {"role": "assistant", "content": "İlk cevap."},
            {"role": "user", "content": "İkinci soru."},
            {"role": "assistant", "content": "İkinci cevap."},
        ],
    }


class TurkishDailyDialoguePreparationTests(unittest.TestCase):
    def test_accepts_alternating_pinned_dialogue_shape(self):
        self.assertEqual(len(validate_dialogue(row(), "train")), 64)

    def test_rejects_role_mismatch(self):
        bad = row()
        bad["messages"][2]["role"] = "assistant"
        with self.assertRaisesRegex(ValueError, "alternate"):
            validate_dialogue(bad, "train")

    def test_flags_contact_patterns_without_retaining_text(self):
        flags = privacy_flags([{"content": "İletişim: kisi@example.com"}])
        self.assertTrue(flags["email"])
        self.assertFalse(flags["tr_mobile"])
        self.assertFalse(flags["11_digit_id_pattern"])


if __name__ == "__main__":
    unittest.main()
