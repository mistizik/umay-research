import unittest
from audit_cards import analyze

class AuditTest(unittest.TestCase):
    def test_signals_and_source(self):
        item={'id':'a/b','tags':['language:tr','modality:text','source_datasets:c/d'], 'cardData':{'license':'cc-by-4.0','source_datasets':['x/y']}, 'description':'Synthetic dataset with personal data and benchmark.'}
        r=analyze(item)
        self.assertEqual(r['status'],'hold'); self.assertLess(r['score'],20)
        self.assertEqual(r['declared_sources'],['c/d','x/y'])
        self.assertIn('sensitive_content_review',r['card_signals'])
        self.assertIn('possible_evaluation_in_description',r['card_signals'])
        self.assertIn('synthetic_or_generated_claim',r['card_signals'])
    def test_sensitive_goes_to_review(self):
        r=analyze({'id':'a/b','tags':['language:tr','modality:text'], 'cardData':{'license':'cc-by-4.0'}, 'description':'medical patient data'})
        self.assertEqual(r['status'],'review')
    def test_missing_info_not_promoted(self):
        r=analyze({'id':'a/b','tags':[]})
        self.assertEqual(r['status'],'hold'); self.assertIn('no_description',r['card_signals'])

    def test_machine_translation_and_legal_tags_are_not_ignored(self):
        base={'cardData':{'license':'cc-by-4.0'},'description':'A text dataset.'}
        translated=analyze({**base,'id':'a/books','tags':['language:tr','modality:text','machine-translation']})
        self.assertIn('synthetic_or_generated_claim',translated['card_signals'])
        legal=analyze({**base,'id':'a/legal','tags':['language:tr','modality:text','legal','ocr']})
        self.assertEqual(legal['status'],'review')
        self.assertIn('extraction_or_ocr_claim',legal['card_signals'])

    def test_reclassifying_does_not_penalize_twice(self):
        from audit_cards import refine_tag_signals
        row=analyze({'id':'a/data','tags':['language:tr','modality:text','legal'],'cardData':{'license':'mit'},'description':'Text'})
        score=row['score']
        refine_tag_signals(row)
        self.assertEqual(row['score'],score);self.assertEqual(row['card_signals'].count('sensitive_content_review'),1)

if __name__ == '__main__': unittest.main()
