import unittest

from pathlib import Path

from benchmark_mot_tokenizers import ROOT, article_hash, bootstrap_difference, parse_args, selected


class MotTokenizerDiagnosticTest(unittest.TestCase):
    def test_verified_sentinel_and_paired_sidecar_are_defaults(self):
        args = parse_args(["--output", "reports/new.json"])
        self.assertEqual(args.tokenizers, ROOT / "data/tokenizer-repro-20261208-sentinel")
        self.assertEqual(args.fit_report, args.tokenizers / "sonuclar.json")

    def test_custom_tokenizers_use_their_own_sidecar(self):
        args = parse_args(["--output", "reports/new.json", "--tokenizers", "custom"])
        self.assertEqual(args.fit_report, Path("custom/sonuclar.json"))

    def test_explicit_sidecar_takes_precedence(self):
        args = parse_args(["--output", "reports/new.json", "--tokenizers", "custom",
                           "--fit-report", "other.json"])
        self.assertEqual(args.fit_report, Path("other.json"))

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
