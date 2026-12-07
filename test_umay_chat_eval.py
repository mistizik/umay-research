import json
import tempfile
import unittest
from pathlib import Path

from generate_umay_chat_predictions import input_messages, tree_sha256
from umay_chat_eval import check, score


class UmayChatEvalTest(unittest.TestCase):
    def test_numeric_translation_and_abstention_checks(self):
        self.assertTrue(check("Toplam 135,75 TL.", {"type": "regex", "pattern": r"(?<!\d)135[,.]75(?!\d)"}))
        self.assertTrue(check("I'll submit the documents tomorrow morning.", {"type": "contains_all", "values": ["documents", "tomorrow", "morning"]}))
        self.assertTrue(check("Vergi numarası belgede belirtilmemiş.", {"type": "contains_any", "values": ["belgede yok", "belirtilmemiş"]}))

    def test_repetition_and_format_checks(self):
        self.assertFalse(check("konu konu konu konu konu konu", {"type": "max_repeated_4gram", "value": 1}))
        self.assertFalse(check("- bir\n- iki\n- üç\n- dört", {"type": "max_bullets", "value": 3}))
        self.assertTrue(check("Birinci cümle. İkinci cümle.", {"type": "max_sentences", "value": 2}))

    def test_score_requires_manual_review_and_reports_missing_or_duplicate_ids(self):
        cases = [{"case_id": "a", "category": "greeting", "checks": [{"type": "contains_any", "values": ["merhaba"]}], "manual_dimensions": ["naturalness"]},
                 {"case_id": "b", "category": "translation", "checks": [{"type": "contains_any", "values": ["documents"]}], "manual_dimensions": ["adequacy"]}]
        predictions = [{"case_id": "a", "output": "Merhaba!"}, {"case_id": "a", "output": "Merhaba again"}, {"case_id": "unknown", "output": "x"}]
        result = score(cases, predictions)
        self.assertEqual(result["automated_checks_passed"], 1)
        self.assertEqual(result["missing_predictions"], ["b"])
        self.assertEqual(result["duplicate_prediction_ids"], ["a"])
        self.assertEqual(result["extra_prediction_ids"], ["unknown"])
        self.assertTrue(result["manual_review_required"])
        self.assertFalse(result["case_results"][1]["automated_screen_pass"])

    def test_adapter_tree_hash_is_content_and_path_sensitive_not_mtime_sensitive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a").write_text("one", encoding="utf-8")
            first = tree_sha256(root)
            (root / "a").touch()
            self.assertEqual(tree_sha256(root), first)
            (root / "b").write_text("two", encoding="utf-8")
            self.assertNotEqual(tree_sha256(root), first)

    def test_generation_drops_reference_assistant_answer(self):
        row = {"messages": [{"role": "user", "content": "Soru?"},
                            {"role": "assistant", "content": "ALTIN CEVAP"}]}
        self.assertEqual(input_messages(row), [{"role": "user", "content": "Soru?"}])


if __name__ == "__main__":
    unittest.main()
