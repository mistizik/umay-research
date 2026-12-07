import unittest

from domain_candidate_screen import offsets, summarize_rows


class DomainCandidateScreenTests(unittest.TestCase):
    def test_offsets_cover_boundaries_without_duplicate_pages(self):
        pages = offsets(10_000)
        self.assertEqual(len(pages), 6)
        self.assertEqual(pages[0], 0)
        self.assertEqual(pages[-1], 9_990)
        self.assertEqual(len(set(pages)), len(pages))
        self.assertEqual(offsets(0), [])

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


if __name__ == '__main__':
    unittest.main()
