import unittest
from triage import classify

class TriageTest(unittest.TestCase):
    def base(self):
        return {'id':'org/turkish-corpus', 'tags':'language:tr|modality:text', 'modalities':'text','licenses':'cc-by-4.0','gated':'False','tasks':'text-generation'}
    def test_candidate(self): self.assertEqual(classify(self.base())['status'], 'candidate')
    def test_benchmark_and_unknown_license_are_held(self):
        row=self.base(); row.update(id='org/turkish-eval', licenses='')
        result=classify(row); self.assertEqual(result['status'],'hold'); self.assertIn('possible_benchmark',result['flags']); self.assertIn('license_unknown',result['flags'])
    def test_exam_and_truthful_benchmarks_are_held(self):
        for name in ('org/yks2024', 'org/truthful_qa_tr'):
            row=self.base(); row['id']=name
            self.assertEqual(classify(row)['status'],'hold')
    def test_restricted_gated_and_modality(self):
        row=self.base(); row.update(licenses='cc-by-nc-4.0', gated='auto', modalities='audio')
        result=classify(row); self.assertEqual(result['status'],'hold'); self.assertIn('restricted_license',result['flags']); self.assertIn('gated',result['flags']); self.assertIn('text_modality_not_tagged',result['flags'])

if __name__ == '__main__': unittest.main()
