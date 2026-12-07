import unittest

from audit_datetime_test import parse_input


class DatetimeInputParserTest(unittest.TestCase):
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
