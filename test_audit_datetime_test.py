import unittest

from audit_datetime_test import TRAIN_SHARDS, expected_inputs, parse_input
from pathlib import Path


class DatetimeInputParserTest(unittest.TestCase):
    def test_test_split_keeps_single_file_hash_compatibility(self):
        hashes, rows = expected_inputs([Path('cached-test.parquet')], 'test')
        self.assertEqual(rows, 5000)
        self.assertEqual(list(hashes), ['cached-test.parquet'])

    def test_train_split_requires_all_pinned_shards(self):
        paths = [Path(name) for name in TRAIN_SHARDS]
        hashes, rows = expected_inputs(paths, 'train')
        self.assertEqual(rows, 490000)
        self.assertEqual(hashes, TRAIN_SHARDS)
        with self.assertRaisesRegex(ValueError, 'all five'):
            expected_inputs(paths[:-1], 'train')

    def test_rejects_unsupported_split(self):
        with self.assertRaisesRegex(ValueError, 'split must be'):
            expected_inputs([Path('test.parquet')], 'validation')

    def test_numeric_date_has_explicit_year(self):
        self.assertEqual(parse_input("X. Zaman kaydı: 01.01.2020 tarihinde 03:19'da"),
                         {'year': 2020, 'month': 1, 'day': 1, 'hour': 3, 'minute': 19,
                          'kind': 'numeric_date'})

    def test_turkish_month_name_has_explicit_year(self):
        self.assertEqual(parse_input('Zaman kaydı: 1 ocak 2020 saat 01:39'),
                         {'year': 2020, 'month': 1, 'day': 1, 'hour': 1, 'minute': 39,
                          'kind': 'month_name_with_year'})

    def test_identifier_template_does_not_invent_year(self):
        result = parse_input('Zaman kaydı: DTE-TE-0000002 randevusu 1 ocak günü saat 04:59')
        self.assertIsNone(result['year'])
        self.assertEqual((result['month'], result['day'], result['hour'], result['minute']), (1, 1, 4, 59))

    def test_train_identifier_prefix_is_supported(self):
        result = parse_input('Zaman kaydı: DTE-TR-0000002 randevusu 1 ocak günü saat 04:59')
        self.assertIsNone(result['year'])
        self.assertEqual((result['month'], result['day'], result['hour'], result['minute']), (1, 1, 4, 59))

    def test_rejects_impossible_calendar_date(self):
        with self.assertRaises(ValueError):
            parse_input('Zaman kaydı: 31 şubat 2020 saat 12:00')

    def test_rejects_zero_year(self):
        with self.assertRaises(ValueError):
            parse_input('Zaman kaydı: 1 ocak 0000 saat 12:00')

    def test_rejects_unknown_format(self):
        with self.assertRaisesRegex(ValueError, 'unrecognized'):
            parse_input('Zaman kaydı: gelecek hafta')


if __name__ == '__main__':
    unittest.main()
