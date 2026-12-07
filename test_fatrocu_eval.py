import json
import unittest

from fatrocu_eval import make_cases, build_prompts, score_predictions


class FatrocuEvalTest(unittest.TestCase):
    def test_dev_set_is_deterministic_and_covers_review_cases(self):
        first, second = make_cases(), make_cases()
        self.assertEqual(first, second)
        self.assertEqual(len(first), 24)
        self.assertEqual(len({case['case_id'] for case in first}), 24)
        self.assertEqual(first[0]['benchmark_version'], 'fatrocu-dev-v0.1')
        self.assertEqual(first[0]['prompt_version'], 'fatrocu-extract-v0.1')
        self.assertEqual(sum(case['expected']['status'] == 'complete' for case in first), 18)
        self.assertEqual(sum(case['expected']['status'] == 'review' for case in first), 6)
        self.assertEqual(build_prompts(first[0]), build_prompts(second[0]))
        self.assertIn(first[0]['document'], build_prompts(first[0])['user'])

    def test_scores_exact_fields_math_review_and_verbatim_evidence(self):
        cases = make_cases()
        predictions = []
        for case in cases:
            expected = case['expected']
            predictions.append({'case_id': case['case_id'], 'output': json.dumps({
                **expected, 'evidence_quote': case['document'].splitlines()[0]
            }, ensure_ascii=False)})
        result = score_predictions(cases, predictions)
        self.assertEqual(result['json_parse_rate'], 1)
        self.assertEqual(result['benchmark_version'], 'fatrocu-dev-v0.1')
        self.assertEqual(result['status_accuracy'], 1)
        self.assertEqual(result['review_recall'], 1)
        self.assertEqual(result['evidence_quote_substring_rate'], 1)
        self.assertTrue(all(value == 1 for value in result['field_exact_accuracy'].values()))
        self.assertTrue(all(value == 1 for value in result['numeric_accuracy_within_0_01_try'].values()))

    def test_wrong_math_and_missing_review_are_separate_failures(self):
        cases = make_cases()
        predictions = []
        for case in cases:
            expected = dict(case['expected'])
            if case['case_id'].endswith('001'):
                expected['total'] += 1
            if case['expected']['status'] == 'review':
                expected['status'] = 'complete'
            predictions.append({'case_id': case['case_id'], 'output': json.dumps(expected)})
        result = score_predictions(cases, predictions)
        self.assertEqual(result['numeric_accuracy_within_0_01_try']['total'], 17 / 18)
        self.assertEqual(result['review_recall'], 0)
        self.assertEqual(result['unnecessary_review_rate'], 0)
        self.assertEqual(result['evidence_quote_substring_rate'], 0)

    def test_duplicate_and_unknown_prediction_ids_are_reported(self):
        cases = make_cases()
        output = json.dumps({'status': 'review', 'evidence_quote': ''})
        predictions = [{'case_id': cases[0]['case_id'], 'output': output},
                       {'case_id': cases[0]['case_id'], 'output': output},
                       {'case_id': 'unknown', 'output': output}]
        result = score_predictions(cases, predictions)
        self.assertEqual(result['duplicate_prediction_ids'], [cases[0]['case_id']])
        self.assertEqual(result['extra_prediction_ids'], ['unknown'])
        self.assertEqual(result['missing_predictions'], 23)


if __name__ == '__main__':
    unittest.main()
