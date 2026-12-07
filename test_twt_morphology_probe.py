import unittest

from twt_morphology_probe import split_for, words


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

    def test_surface_words_reconstruct_annotated_text(self):
        sample = """# sent_id = test:1
# text = kitaplarımız geldi
1\tkitap\tkitap\tNOUN\tNN\t_\t0\troot\t_\tSpaceAfter=No
2\tlar\t_\tNOUN\tNN\t_\t1\tig\t_\tSpaceAfter=No
3\tımız\t_\tNOUN\tNN\t_\t1\tig\t_\t_
4\tgeldi\tgel\tVERB\tVB\t_\t0\troot\t_\t_"""
        self.assertEqual(" ".join(surface for surface, _, _ in words(sample)), "kitaplarımız geldi")


if __name__ == "__main__":
    unittest.main()
