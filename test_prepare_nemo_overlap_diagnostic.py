import unittest

from audit_chat_dev_overlap import prompt_overlap
from prepare_nemo_overlap_diagnostic import filtered


class FilterDiagnosticTests(unittest.TestCase):
    def test_exact_match_excludes_siblings_and_uses_language_specific_index(self):
        def row(key, lang, text, **more):
            return {"case_id": key, "language": lang, "source": "fixture",
                    "messages": [{"role": "user", "content": text}], **more}
        cases = [row("one", "tr", "Merhaba", source_group_id="g"),
                 row("two", "tr", "Farklı bir soru", source_group_id="g"),
                 row("three", "en", "Merhaba")]
        kept, flags = filtered(cases, {"tr": prompt_overlap(["merhaba"]), "en": prompt_overlap([])})
        self.assertEqual(kept, [cases[-1]])
        self.assertEqual(flags, {("tr", "fixture", "exact"): 1})
