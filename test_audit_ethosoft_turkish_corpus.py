import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audit_ethosoft_turkish_corpus import audit


class EthosoftCorpusAuditTests(unittest.TestCase):
    def test_hashes_and_aggregate_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train-000006.parquet"
            table = pa.table({
                "text": ["Türkçe örnek metin.", "E-posta hello@example.com. Tüm hakları saklıdır."],
                "source_dataset": ["source-a", "source-b"],
                "source_split": ["train", "test"],
                "source_field": ["text", "body"],
                "text_hash": ["same", "same"],
                "n_chars": [19, 49],
                "n_words": [3, 6],
            })
            pq.write_table(table, path)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            (root / "manifest.json").write_text(json.dumps({
                "dataset": "test/source",
                "revision": "pinned",
                "files": [{"path": path.name, "bytes": path.stat().st_size, "sha256": digest}],
            }))

            result = audit(root)

            self.assertTrue(result["file_hashes_verified"])
            self.assertEqual(result["counts"]["rows"], 2)
            self.assertEqual(result["counts"]["privacy_email"], 1)
            self.assertEqual(result["counts"]["copyright_signal_rows"], 1)
            self.assertEqual(result["counts"]["repeated_publisher_text_hash_rows"], 1)
            self.assertEqual(result["source_split_rows"], {"test": 1, "train": 1})

    def test_rejects_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train-000006.parquet"
            pq.write_table(pa.table({
                "text": ["text"], "source_dataset": ["source"], "source_split": ["train"],
                "source_field": ["text"], "text_hash": ["hash"], "n_chars": [4], "n_words": [1],
            }), path)
            (root / "manifest.json").write_text(json.dumps({"files": [{"path": path.name, "bytes": path.stat().st_size, "sha256": "bad"}]}))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                audit(root)


if __name__ == "__main__":
    unittest.main()
