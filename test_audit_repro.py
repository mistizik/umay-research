import unittest
from types import SimpleNamespace
from audit_repro import compare


class ReproTest(unittest.TestCase):
    def test_detects_id_and_segmentation_changes_without_text_output(self):
        class Fake:
            def __init__(self, other): self.other = other
            def get_vocab(self): return {'a': 1 if self.other else 0, 'b': 2}
            def encode(self, text, add_special_tokens=False):
                return SimpleNamespace(ids=[1, 2] if self.other else [0], tokens=['a', 'b'] if self.other else ['a'])
            def decode(self, ids, skip_special_tokens=False): return 'aynı'
        row = {'text': 'gizli metin', 'language': 'tr', 'kind': 'test'}
        result = compare(Fake(False), Fake(True), [row])
        self.assertEqual(result['vocab']['shared_with_different_ids'], 1)
        self.assertEqual(result['groups']['tr:test'], {'documents': 1, 'different_token_ids': 1,
                         'different_token_strings': 1, 'different_token_counts': 1, 'different_decoded_text': 0})
        self.assertNotIn('gizli metin', str(result))
