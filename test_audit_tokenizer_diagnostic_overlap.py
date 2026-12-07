import unittest

from audit_tokenizer_diagnostic_overlap import exact_overlap_counts


class TokenizerDiagnosticOverlapTests(unittest.TestCase):
    def test_counts_casefolded_whitespace_normalized_exact_matches(self):
        probe = [{'text': 'Türkçe   belge'}]
        corpora = {'model': {'train': [{'text': ' türkçe belge '}, {'text': 'başka'}],
                            'test': [{'text': 'Türkçe belge'}]}}
        self.assertEqual(exact_overlap_counts(probe, corpora),
                         {'model': {'train': 1, 'test': 1}})

    def test_reports_zero_for_nonmatching_diagnostic(self):
        self.assertEqual(exact_overlap_counts([{'text': 'bir örnek'}],
                                              {'fit': {'train': [{'text': 'başka örnek'}]}}),
                         {'fit': {'train': 0}})


if __name__ == '__main__':
    unittest.main()
