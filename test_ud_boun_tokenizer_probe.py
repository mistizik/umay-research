import unittest

from ud_boun_tokenizer_probe import bucket, feature_names, paired_sentence_bootstrap, parse_sentence


class BounConlluParsingTest(unittest.TestCase):
    def test_collapses_multiword_surface_and_unions_feature_names(self):
        sample = """# sent_id = sample:1
# text = ağlayacaktı.
1-2\tağlayacaktı\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No
1\tağlayacak\tağla\tVERB\t_\tAspect=Prosp|VerbForm=Part\t0\troot\t_\t_
2\ttı\ty\tAUX\t_\tAspect=Perf|Tense=Past\t1\tcop\t_\tSpaceAfter=No
3\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_
"""
        text, words = parse_sentence(sample)
        self.assertEqual(text, "ağlayacaktı.")
        self.assertEqual([word["form"] for word in words], ["ağlayacaktı", "."])
        self.assertTrue(words[0]["is_multiword_token"])
        self.assertEqual(words[0]["features"], {"Aspect", "VerbForm", "Tense"})

    def test_feature_count_buckets(self):
        self.assertEqual(feature_names("Case=Dat|Number=Plur"), {"Case", "Number"})
        self.assertEqual(bucket(0), "0")
        self.assertEqual(bucket(2), "2")
        self.assertEqual(bucket(3), "3+")

    def test_rejects_text_reconstruction_mismatch(self):
        sample = """# text = başka
1\tkelime\tkelime\tNOUN\t_\t_\t0\troot\t_\t_
"""
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            parse_sentence(sample)

    def test_paired_sentence_bootstrap_is_deterministic(self):
        rows = {
            "bpe": [{"tokens": 1, "bytes": 2}, {"tokens": 2, "bytes": 2}],
            "unigram": [{"tokens": 2, "bytes": 2}, {"tokens": 3, "bytes": 2}],
        }
        result = paired_sentence_bootstrap(rows, "bpe", "unigram", "tokens", "bytes", seed=7, iterations=100)
        self.assertEqual(result["candidate_minus_baseline"], 0.5)
        self.assertEqual(result["paired_sentence_clusters"], 2)
        self.assertEqual(result, paired_sentence_bootstrap(rows, "bpe", "unigram", "tokens", "bytes", seed=7, iterations=100))

    def test_paired_sentence_bootstrap_rejects_unaligned_sources(self):
        with self.assertRaises(ValueError):
            paired_sentence_bootstrap({"bpe": [], "unigram": []}, "bpe", "unigram", "tokens", "bytes", seed=7)


if __name__ == "__main__":
    unittest.main()
