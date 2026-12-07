import json
import tempfile
import unittest
from pathlib import Path

from audit_lavoir_posteriors import audit, posterior, profiles_for


class LavoirPosteriorAuditTest(unittest.TestCase):
    def setUp(self):
        self.schema = {
            'units': {'a': 'A', 'b': 'B'},
            'slots': {
                'kind': {'values': {'x': 0.25, 'y': 0.75}},
                'channel': {'values': {'web': 0.5, 'app': 0.5}},
            },
            'rules': [
                {'if': {'kind': ['x']}, 'unit': 'a'},
                {'if': {'channel': ['app']}, 'unit': 'b'},
                {'else': 'a'},
            ],
        }
        self.slots, self.profiles = profiles_for(self.schema)

    def test_ordered_rules_and_conditioned_soft_posterior(self):
        self.assertEqual(posterior(self.schema, self.slots, self.profiles, {}),
                         {'a': 0.625, 'b': 0.375})
        self.assertEqual(posterior(self.schema, self.slots, self.profiles,
                                   {'kind': 'x'}), {'a': 1.0, 'b': 0.0})

    def test_rejects_unknown_or_impossible_evidence(self):
        with self.assertRaises(ValueError):
            posterior(self.schema, self.slots, self.profiles, {'unknown': 'x'})
        with self.assertRaises(ValueError):
            posterior(self.schema, self.slots, self.profiles, {'kind': 'missing'})

    def test_audit_reports_hashes_without_row_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema_path = root / 'schema.json'
            data_path = root / 'train.jsonl'
            schema_path.write_text(json.dumps(self.schema), encoding='utf-8')
            data_path.write_text(json.dumps({
                'id': 'private-id', 'state': [{'text': 'private text'}],
                'evidence': {}, 'target': {'a': 0.625, 'b': 0.375},
            }) + '\n', encoding='utf-8')
            result = audit(schema_path, data_path)

        self.assertEqual(result['rows'], 1)
        self.assertEqual(result['probabilities_compared'], 2)
        self.assertEqual(result['mismatches'], 0)
        self.assertNotIn('private-id', str(result))
        self.assertNotIn('private text', str(result))

    def test_audit_rejects_non_finite_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema_path = root / 'schema.json'
            data_path = root / 'train.jsonl'
            schema_path.write_text(json.dumps(self.schema), encoding='utf-8')
            data_path.write_text(json.dumps({
                'evidence': {}, 'target': {'a': float('nan'), 'b': 0.375},
            }) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'invalid row/schema'):
                audit(schema_path, data_path)


if __name__ == '__main__':
    unittest.main()
