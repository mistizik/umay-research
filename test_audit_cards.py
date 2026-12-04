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

if __name__ == '__main__': unittest.main()
