import contextlib, hashlib, importlib.util, io, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

import audit_fineweb2 as audit


@unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'pyarrow is required for Parquet audit tests')
class FineWeb2AuditTest(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shard = self.root / '0000.parquet'
        table = pa.table({
            'text': ['Türkçe içerik', 'e-posta: deneme@example.org, VKN: 1234567890', '   '],
            'id': ['a', 'b', 'c'],
            'url': ['https://example.org/a', 'https://example.org/b', 'https://example.org/c'],
            'date': ['2025-01-01'] * 3,
            'language_score': [1.0, 0.99, 0.8],
            'minhash_cluster_size': [1, 2, None],
            'fasttext_clean_score': [0.95, 0.8, None],
        })
        pq.write_table(table, self.shard)
        self.size = self.shard.stat().st_size
        self.sha256 = hashlib.sha256(self.shard.read_bytes()).hexdigest()

    def run_audit(self, output, expected_size, expected_sha=None):
        manifest = {
            'dataset': audit.PINNED_DATASET,
            'hub_revision_before': audit.PINNED_REVISION,
            'parquet_conversion_revision': '1' * 40,
            'sha256_source': 'Hub LFS oid on pinned dataset revision; conversion shard hashes matched',
            'expected_total_bytes': expected_size,
            'files': [{'filename': '0000.parquet', 'size_bytes': expected_size,
                       'sha256': expected_sha or self.sha256}],
        }
        (self.root / 'manifest.json').write_text(json.dumps(manifest))
        args = ['audit_fineweb2.py', str(self.root), '--output', str(output)]
        with (patch.object(audit, 'PINNED_SHARDS', 1),
              patch.object(audit, 'PINNED_BYTES', expected_size),
              patch.object(sys, 'argv', args),
              contextlib.redirect_stdout(io.StringIO())):
            audit.main()
        return json.loads(output.read_text())

    def test_complete_shard_is_hashed_scanned_and_raw_text_is_not_saved(self):
        result = self.run_audit(self.root / 'audit.json', self.size)
        self.assertEqual(result['status'], 'integrity_complete')
        self.assertEqual((result['complete_shards'], result['complete_bytes'], result['rows_scanned']), (1, self.size, 3))
        self.assertEqual(result['counts']['empty_text_rows'], 1)
        self.assertEqual(result['limited_privacy_rows_by_pattern'], {'email': 1, 'tax_id_label': 1})
        self.assertEqual(len(result['files'][0]['sha256']), 64)
        self.assertFalse(result['text_retained'])
        self.assertNotIn('deneme@example.org', json.dumps(result))

    def test_partial_shard_is_incomplete_without_merging_row_counts(self):
        output = self.root / 'partial-audit.json'
        with self.assertRaises(SystemExit) as exit_info:
            self.run_audit(output, self.size + 1)
        result = json.loads(output.read_text())
        self.assertEqual(exit_info.exception.code, 2)
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['complete_shards'], 0)
        self.assertEqual(result['rows_scanned'], 0)

    def test_source_hash_mismatch_is_incomplete_without_scanning_rows(self):
        output = self.root / 'hash-mismatch-audit.json'
        with self.assertRaises(SystemExit) as exit_info:
            self.run_audit(output, self.size, '0' * 64)
        result = json.loads(output.read_text())
        self.assertEqual(exit_info.exception.code, 2)
        self.assertEqual(result['files'][0]['status'], 'source_hash_mismatch')
        self.assertEqual(result['rows_scanned'], 0)


if __name__ == '__main__':
    unittest.main()
