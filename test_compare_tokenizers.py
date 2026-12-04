import unittest
from compare_tokenizers import paired_bootstrap

class ComparisonTest(unittest.TestCase):
    def test_direction_and_seed_are_stable(self):
        rows=[(8,10,20),(9,11,20),(7,9,20)]
        a=paired_bootstrap(rows,iterations=50,seed=2)
        self.assertEqual(a,paired_bootstrap(rows,iterations=50,seed=2))
        self.assertAlmostEqual(a['difference_tokens_per_byte'],-0.1)
        self.assertEqual(a['bootstrap_95_interval'],[-0.1,-0.1])
    def test_empty_rejected(self):
        with self.assertRaises(ValueError): paired_bootstrap([])

if __name__=='__main__':unittest.main()
