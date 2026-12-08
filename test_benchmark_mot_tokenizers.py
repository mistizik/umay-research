import unittest

from benchmark_mot_tokenizers import article_hash, bootstrap_difference, selected


class MotTokenizerDiagnosticTest(unittest.TestCase):
    def test_sampling_and_article_hash_are_stable(self):
        self.assertEqual(selected('same-article.json'), selected('same-article.json'))
        self.assertTrue(selected('same-article.json', modulus=1))
        self.assertEqual(article_hash('ÇAĞR\n  yap'), article_hash('çağr yap'))

    def test_bootstrap_is_paired_and_reproducible(self):
        rows = [{'text': 'a' * 10}, {'text': 'b' * 20}, {'text': 'c' * 30}]
        a = bootstrap_difference(rows, [2, 4, 6], [3, 5, 7], iterations=100, seed=9)
        self.assertEqual(a, bootstrap_difference(rows, [2, 4, 6], [3, 5, 7], iterations=100, seed=9))
        self.assertAlmostEqual(a['difference_tokens_per_byte'], -3 / 60)

    def test_empty_bootstrap_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_difference([], [], [])


if __name__ == '__main__':
    unittest.main()
