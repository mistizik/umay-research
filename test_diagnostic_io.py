import hashlib, json, tempfile, unittest
from pathlib import Path
from diagnostic_io import load_diagnostic


class DiagnosticIOTest(unittest.TestCase):
    def test_checks_hash_source_splits_and_unique_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe = root/'probe.jsonl'
            probe.write_text(json.dumps({'id': 'one', 'text': 'sample'})+'\n')
            sha = hashlib.sha256(probe.read_bytes()).hexdigest()
            (root/'manifest.json').write_text(json.dumps({
                'status': 'complete', 'probe_sha256': sha, 'selected': 1,
                'train_sha256': 'train', 'validation_sha256': 'validation'}))
            corpus = {'files_sha256': {'train.jsonl': 'train', 'validation.jsonl': 'validation'}}
            self.assertEqual(load_diagnostic(root, corpus)[1], sha)
            with self.assertRaisesRegex(ValueError, 'different corpus'):
                load_diagnostic(root, {'files_sha256': {'train.jsonl': 'changed', 'validation.jsonl': 'validation'}})
            probe.write_text((json.dumps({'id': 'same', 'text': 'a'})+'\n')*2)
            meta = json.loads((root/'manifest.json').read_text())
            meta.update(selected=2, probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest())
            (root/'manifest.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'row count or IDs'):
                load_diagnostic(root, corpus)
            probe.write_text(json.dumps({'id': 'one', 'text': 'altered'})+'\n')
            with self.assertRaisesRegex(ValueError, 'altered'):
                load_diagnostic(root, corpus)


if __name__ == '__main__':
    unittest.main()
