import unittest

from twt_morphology_probe import lemma_group, paired_sentence_bootstrap, split_for, words


class TreebankWordParsingTest(unittest.TestCase):
    def test_glues_morph_groups_and_keeps_word_edges_separate(self):
        sample = """# sent_id = test:1
1\tkitap\tkitap\tNOUN\tNN\t_\t0\troot\t_\tSpaceAfter=No
2\tlar\t_\tNOUN\tNN\t_\t1\tig\t_\tSpaceAfter=No
3\tımız\t_\tNOUN\tNN\t_\t2\tig\t_\t_
4\tgeldi\tgel\tVERB\tVB\t_\t0\troot\t_\t_"""
        self.assertEqual(list(words(sample)), [("kitaplarımız", (5, 8), "kitap"), ("geldi", (), "gel")])

    def test_official_sentence_split(self):
        self.assertEqual([split_for(i) for i in range(10)], ["train"] * 8 + ["dev", "test"])

    def test_lemma_group_is_stable_and_source_independent(self):
        self.assertEqual(lemma_group("kitap"), lemma_group("kitap"))
        self.assertEqual(lemma_group("kitap"), "reference")

    def test_lemma_group_rejects_missing_lemma(self):
        with self.assertRaises(ValueError):
            lemma_group("_")

    def test_surface_words_reconstruct_annotated_text(self):
        sample = """# sent_id = test:1
# text = kitaplarımız geldi
1\tkitap\tkitap\tNOUN\tNN\t_\t0\troot\t_\tSpaceAfter=No
2\tlar\t_\tNOUN\tNN\t_\t1\tig\t_\tSpaceAfter=No
3\tımız\t_\tNOUN\tNN\t_\t1\tig\t_\t_
4\tgeldi\tgel\tVERB\tVB\t_\t0\troot\t_\t_"""
        self.assertEqual(" ".join(surface for surface, _, _ in words(sample)), "kitaplarımız geldi")

    def test_paired_sentence_bootstrap_is_deterministic_and_uses_clusters(self):
        records = {
            "bpe": {0: {"aligned": 1, "gold": 2}, 1: {"aligned": 2, "gold": 2}},
            "unigram": {0: {"aligned": 2, "gold": 2}, 1: {"aligned": 2, "gold": 2}},
        }
        result = paired_sentence_bootstrap(records, "bpe", "unigram", "aligned", "gold", iterations=100, seed=3)
        self.assertEqual(result["difference_candidate_minus_baseline"], 0.25)
        self.assertEqual(result["bootstrap_95_interval"], [0.0, 0.5])
        self.assertEqual(result["paired_dev_sentence_clusters"], 2)
        self.assertEqual(result, paired_sentence_bootstrap(records, "bpe", "unigram", "aligned", "gold", iterations=100, seed=3))

    def test_paired_sentence_bootstrap_rejects_missing_clusters(self):
        with self.assertRaises(ValueError):
            paired_sentence_bootstrap({"bpe": {}, "unigram": {}}, "bpe", "unigram", "aligned", "gold")


if __name__ == "__main__":
    unittest.main()
