import json
import tempfile
import unittest
from pathlib import Path

from audit_lavoir_voi_consistency import audit_file


class LavoirVoiConsistencyTest(unittest.TestCase):
    def test_detects_variation_without_retaining_row_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.jsonl'
            rows = [
                {'id': 'private-1', 'state': [{'text': 'private text'}],
                 'evidence': {'topic': ['a']}, 'oracle_voi': {'channel': 0.1}},
                {'id': 'private-2', 'state': [{'text': 'private text'}],
                 'evidence': {'topic': ['a']}, 'oracle_voi': {'channel': 0.3}},
                {'id': 'private-3', 'state': [{'text': 'private text'}],
                 'evidence': {'topic': ['b']}, 'oracle_voi': {'channel': 0.2}},
            ]
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            report = audit_file(path)

        self.assertEqual(report['rows'], 3)
        self.assertEqual(report['unique_evidence_states'], 2)
        self.assertEqual(report['same_evidence_slot_groups_compared'], 1)
        self.assertEqual(report['same_evidence_slot_groups_with_variation'], 1)
        self.assertAlmostEqual(report['max_within_group_range'], 0.2)
        self.assertNotIn('private-1', str(report))
        self.assertNotIn('private text', str(report))

    def test_rejects_non_finite_voi(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.jsonl'
            path.write_text('{"evidence":{},"oracle_voi":{"x":NaN}}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'invalid evidence/oracle_voi'):
                audit_file(path)


if __name__ == '__main__':
    unittest.main()
