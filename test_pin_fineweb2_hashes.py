import hashlib, json, tempfile, unittest
from pathlib import Path

from pin_fineweb2_hashes import DATASET, REVISION, SHARDS, TOTAL_BYTES, pin


class PinFineWeb2HashesTest(unittest.TestCase):
    def fixture(self):
        sizes = [TOTAL_BYTES // SHARDS + (index < TOTAL_BYTES % SHARDS) for index in range(SHARDS)]
        source, converted, files = [], [], []
        for index, size in enumerate(sizes):
            name = f'{index:04d}.parquet'
            source_name = f'train-{index:05d}-of-{SHARDS:05d}.parquet'
            digest = hashlib.sha256(str(index).encode()).hexdigest()
            source.append({'path': f'data/{source_name}', 'size': size, 'lfs': {'oid': digest}})
            converted.append({'path': f'default/train/{name}', 'size': size, 'lfs': {'oid': digest}})
            files.append({'filename': name, 'size_bytes': size, 'url': f'https://example.org/{name}'})
        manifest = {'dataset': DATASET, 'hub_revision_before': REVISION,
                    'expected_total_bytes': TOTAL_BYTES, 'files': files}
        revision = '1' * 40
        responses = {
            '/refs': {'converts': [{'name': 'parquet', 'targetCommit': revision}]},
            f'/tree/{REVISION}?recursive=true': source,
            f'/tree/{revision}?recursive=true': converted,
        }
        return manifest, responses

    def test_pins_hashes_only_after_all_source_shards_match(self):
        manifest, responses = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'manifest.json'
            path.write_text(json.dumps(manifest))
            result = pin(path, lambda url: next(value for suffix, value in responses.items() if url.endswith(suffix)))
            saved = json.loads(path.read_text())
        self.assertEqual(result['shards_with_sha256'], SHARDS)
        self.assertEqual(saved['parquet_conversion_revision'], '1' * 40)
        self.assertEqual(saved['files'][0]['sha256'], hashlib.sha256(b'0').hexdigest())
        self.assertTrue(all(len(item['sha256']) == 64 for item in saved['files']))

    def test_source_mismatch_leaves_original_manifest_unchanged(self):
        manifest, responses = self.fixture()
        responses[f"/tree/{'1' * 40}?recursive=true"][0]['lfs']['oid'] = '0' * 64
        original = json.dumps(manifest)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'manifest.json'
            path.write_text(original)
            with self.assertRaisesRegex(ValueError, 'differs from pinned source'):
                pin(path, lambda url: next(value for suffix, value in responses.items() if url.endswith(suffix)))
            self.assertEqual(path.read_text(), original)


if __name__ == '__main__': unittest.main()
