import unittest

from domain_candidate_screen import failed_sample_status, offsets, summarize_rows


class DomainCandidateScreenTests(unittest.TestCase):
    def test_offsets_cover_boundaries_without_duplicate_pages(self):
        pages = offsets(10_000)
        self.assertEqual(len(pages), 6)
        self.assertEqual(pages[0], 0)
        self.assertEqual(pages[-1], 9_990)
        self.assertEqual(len(set(pages)), len(pages))
        self.assertEqual(offsets(0), [])
        self.assertEqual(offsets(25), [0, 10, 20])
        self.assertEqual(offsets(60), [0, 10, 20, 30, 40, 50])

    def test_summary_counts_duplicates_and_privacy_without_exposing_text(self):
        secret = 'E-posta sample.person@example.test ve fatura 1234567890'
        rows = [{'text': secret, 'tur': 'fatura'}, {'text': secret, 'tur': 'fatura'}]
        summary = summarize_rows(rows, [{'name': 'text', 'type': {'dtype': 'string'}}])
        encoded = str(summary)
        self.assertEqual(summary['rows_received'], 2)
        self.assertEqual(summary['unique_sampled_rows'], 1)
        self.assertEqual(summary['duplicate_sampled_rows'], 1)
        self.assertEqual(summary['limited_privacy_pattern_rows_by_type']['email'], 2)
        self.assertNotIn(secret, encoded)
        self.assertNotIn('sample.person@example.test', encoded)

    def test_summary_includes_short_turkish_workflow_fields(self):
        row = {'event': 'onaylandı', 'rationale_tr': 'Fatura yeniden incelendi.'}
        summary = summarize_rows([row], [])
        self.assertEqual(summary['rows_with_turkish_specific_characters_in_text_fields'], 1)
        self.assertEqual(summary['nonempty_text_field_rows'], {'event': 1, 'rationale_tr': 1})

    def test_viewer_failure_distinguishes_partial_from_empty_sample(self):
        self.assertEqual(failed_sample_status([]), 'viewer_unavailable')
        self.assertEqual(failed_sample_status([{'summary': {'rows_received': 60}}]), 'partial_sample_failure')


if __name__ == '__main__':
    unittest.main()
