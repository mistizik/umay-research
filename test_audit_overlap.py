import unittest
from audit_overlap import audit


class OverlapTest(unittest.TestCase):
    def test_counts_each_validation_document_once_and_marks_short(self):
        text = ' '.join(f'kelime{i}' for i in range(50))
        row = lambda text: {'text': text, 'language': 'tr', 'kind': 'sample'}
        groups = audit([row(text), row(text)], [row(text + ' ek'), row('kısa metin')])
        self.assertEqual(groups['tr:sample'], {'documents': 2, 'too_short': 1,
                                                'at_least_0.6': 1, 'at_least_0.7': 1, 'at_least_0.8': 1,
                                                'at_least_0.9': 1})

    def test_counts_moderate_overlap_separately(self):
        text = ' '.join(f'kelime{i}' for i in range(50))
        row = lambda text: {'text': text, 'language': 'tr', 'kind': 'sample'}
        extra = ' '.join(f'ek{i}' for i in range(25))
        groups = audit([row(text)], [row(text + ' ' + extra)])
        self.assertEqual(groups['tr:sample'], {'documents': 1, 'at_least_0.6': 1})
