import unittest

from audit_structured_summarization import content_fingerprint, summary_template


def row_fixture():
    return {
        "id": "SUM-VA-0000001",
        "document": "Ayşe Yılmaz, Umut Akademi ekibiyle Adana merkezinde mesai sonunda veri bilimi kapsamında mavi defter kaydı üzerinde çalıştı. SUM-VA-0000001 numaralı kayıt kontrol ekibine aktarıldı. Ekip veri bilimi ölçütlerini doğruladı ve işlem aynı gün kapatıldı.",
        "summary": "SUM-VA-0000001: Ayşe Yılmaz, Adana merkezinde Umut Akademi ile mavi defter kaydını veri bilimi kapsamında tamamladı.",
        "domain": "constructed_operations",
        "split_group": "Ayşe Yılmaz|Adana|Umut Akademi|mavi defter|mesai sonunda",
    }


class StructuredSummarizationAuditTests(unittest.TestCase):
    def test_content_fingerprint_normalizes_ids_and_space(self):
        row = row_fixture()
        expected = content_fingerprint(row)
        row["document"] = row["document"].replace("SUM-VA-0000001", "SUM-TE-9999999")
        row["document"] = "   " + row["document"].replace(" ", "   ")
        self.assertEqual(content_fingerprint(row), expected)

    def test_summary_template_masks_all_slot_values(self):
        first = summary_template(row_fixture())
        second = row_fixture()
        second.update({
            "id": "SUM-VA-0000002",
            "document": second["document"].replace("Ayşe Yılmaz", "Zeynep Kaya"),
            "summary": "SUM-VA-0000002: Zeynep Kaya, Konya merkezinde Mavi Sistemler ile kamp çadırı kaydını afet hazırlığı kapsamında tamamladı.",
            "split_group": "Zeynep Kaya|Konya|Mavi Sistemler|kamp çadırı|hafta sonunda",
        })
        self.assertEqual(first, summary_template(second))
        self.assertEqual(first, "<ID>: <PERSON>, <CITY> merkezinde <ORGANIZATION> ile <OBJECT> kaydını <TOPIC> kapsamında tamamladı.")

    def test_summary_template_rejects_missing_topic_slot(self):
        row = row_fixture()
        row["summary"] = "Özet alanı bozuk."
        with self.assertRaises(ValueError):
            summary_template(row)


if __name__ == "__main__":
    unittest.main()
