import json
import tempfile
import unittest
from pathlib import Path

from audit_lavoir_prompts import audit_file


class LavoirConversationAuditTest(unittest.TestCase):
    def test_groups_full_normalized_states_and_keeps_soft_target(self):
        base = {
            'state': [
                {'role': 'user', 'text': 'Başvuru durumu'},
                {'role': 'assistant', 'text': 'Hangi işlem?'}
            ],
            'evidence': {'service': 'x'},
            'target': {'a': 0.5, 'b': 0.5},
            'kind': 'same'
        }
        rows = [
            {**base, 'gold': 'a'},
            {**base, 'state': [
                {'role': 'user', 'text': '  Başvuru durumu  '},
                {'role': 'assistant', 'text': 'Hangi işlem?  '}
            ], 'gold': 'b'},
            {**base, 'state': [base['state'][0], {'role': 'assistant', 'text': 'Nereye başvurdunuz?'}], 'gold': 'a'}
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.jsonl'
            path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
            result = audit_file(path)

        self.assertEqual(result['rows'], 3)
        self.assertEqual(result['unique_normalized_full_states'], 2)
        self.assertEqual(result['repeated_full_state_groups'], 1)
        self.assertEqual(result['repeated_full_states_with_multiple_gold_labels'], 1)
        self.assertEqual(result['repeated_full_states_with_multiple_target_distributions'], 0)
        self.assertEqual(result['repeated_full_state_and_evidence_groups'], 1)
        self.assertNotIn('Başvuru durumu', str(result))


if __name__ == '__main__':
    unittest.main()
