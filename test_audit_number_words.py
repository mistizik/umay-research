import unittest

from audit_number_words import matches_split, number_to_words, under1000


class NumberWordsAuditTests(unittest.TestCase):
    def test_independent_conversion_boundaries(self):
        cases = {
            0: 'sıfır', 98: 'doksan sekiz', 100: 'yüz', 101: 'yüz bir',
            999: 'dokuz yüz doksan dokuz', 1000: 'bin',
            1001: 'bin bir', 101000: 'yüz bir bin',
            999999: 'dokuz yüz doksan dokuz bin dokuz yüz doksan dokuz',
        }
        for number, expected in cases.items():
            with self.subTest(number=number):
                self.assertEqual(number_to_words(number), expected)

    def test_split_residue_boundaries(self):
        self.assertTrue(matches_split(0, 'train'))
        self.assertTrue(matches_split(97, 'train'))
        self.assertFalse(matches_split(98, 'train'))
        self.assertFalse(matches_split(99, 'train'))
        self.assertTrue(matches_split(198, 'validation'))
        self.assertFalse(matches_split(199, 'validation'))
        with self.assertRaises(ValueError):
            matches_split(1, 'test')

    def test_rejects_out_of_range_and_non_integer_values(self):
        for value in (-1, 1000000, True, 1.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                number_to_words(value)

    def test_under1000_zero_is_empty_inside_larger_number(self):
        self.assertEqual(under1000(0), '')
        self.assertEqual(number_to_words(100000), 'yüz bin')


if __name__ == '__main__':
    unittest.main()
