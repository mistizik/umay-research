import unittest
import json
from tokenizers import Tokenizer, models
from audit_unigram_repro import canonical_vocab, compare, rounding_diagnostic


class UnigramReproTest(unittest.TestCase):
    def test_canonical_vocab_keeps_unknown_first_and_sorts_tokens(self):
        model = {'model': {'vocab': [['z', -2.14], ['[UNK]', 0], ['a', -1.04]]}}
        self.assertEqual(canonical_vocab(model, 1), [['[UNK]', 0], ['a', -1.0], ['z', -2.1]])

    def test_rounding_diagnostic_separates_artifact_match_from_segmentation_change(self):
        vocab_a = [('[UNK]', 0), ('a', -1.14), ('b', -1.86), ('ab', -1.0)]
        vocab_b = [('[UNK]', 0), ('b', -1.85), ('a', -1.13), ('ab', -1.0)]
        first = Tokenizer(models.Unigram(vocab=vocab_a, unk_id=0))
        second = Tokenizer(models.Unigram(vocab=vocab_b, unk_id=0))
        first_json, second_json = json.loads(first.to_str()), json.loads(second.to_str())
        rows = [{'text': 'ab', 'language': 'tr', 'kind': 'probe'}]
        result = rounding_diagnostic(first_json, second_json, first, rows, digits=(1,))['1']
        self.assertTrue(result['canonical_vocab_matches_across_artifacts'])
        self.assertEqual(result['validation_documents_with_token_count_change_vs_first'], 0)

    def test_compare_reports_id_changes_without_text(self):
        first = Tokenizer(models.Unigram(vocab=[('[UNK]', 0), ('a', -1), ('b', -1)], unk_id=0))
        second = Tokenizer(models.Unigram(vocab=[('[UNK]', 0), ('b', -1), ('a', -1)], unk_id=0))
        rows = [{'text': 'ULTRASECRET-Z9', 'language': 'tr', 'kind': 'probe'}]
        result = compare(first, second, rows)
        self.assertEqual(result['validation']['tr:probe']['different_token_strings'], 0)
        self.assertNotIn('ULTRASECRET-Z9', str(result))


if __name__ == '__main__':
    unittest.main()
