import unittest
from audit_privacy import audit


class PrivacyAuditTest(unittest.TestCase):
    def test_all_supported_categories_count_without_exporting_text(self):
        rows = [{'language': 'tr', 'kind': 'synthetic', 'text': text} for text in
                ('E-posta: kisi@example.org, VKN: 1234567890', 'VKN: 1234567890', 'Metin')]
        result = audit(rows)
        self.assertEqual(result['tr:synthetic'], {'documents': 3, 'email': 1, 'tax_id_label': 2})
        self.assertNotIn('kisi@example.org', str(result))
