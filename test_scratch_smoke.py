import unittest
from types import SimpleNamespace
from scratch_smoke import encode_rows


class ScratchTest(unittest.TestCase):
    def test_truncates_each_document_and_skips_too_short(self):
        class Fake:
            def encode(self, text, add_special_tokens=False):
                return SimpleNamespace(ids=list(range(int(text))))
        rows = [{'text': '1'}, {'text': '5'}, {'text': '3'}]
        self.assertEqual(encode_rows(Fake(), rows, limit=3), [[0, 1, 2], [0, 1, 2]])
