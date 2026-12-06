import unittest
from audit_parquet_candidate import analyze


class CandidateAuditTest(unittest.TestCase):
    def test_counts_short_privacy_and_overlap_without_exporting_text(self):
        text = ' '.join('kelime' + str(i) for i in range(40))
        result = analyze([text, text, 'kısa', 'mail test@example.org'], [{'text': text}])
        self.assertEqual(result['sampled_rows'], 4)
        self.assertEqual(result['sample_exact_duplicate'], 1)
        self.assertEqual(result['reference_exact'], 2)
        self.assertEqual(result['reference_near_07'], 2)
        self.assertEqual(result['privacy_email'], 1)
        self.assertEqual(result['no_comparable_window'], 2)
