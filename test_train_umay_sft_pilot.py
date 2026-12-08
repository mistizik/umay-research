import tempfile
import unittest
from pathlib import Path

from pilot_artifacts import persist_archive, sha256_file


class PersistArchiveTest(unittest.TestCase):
    def test_persisted_archive_is_atomic_and_hash_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "pilot.zip"
            destination = root / "persistent"
            destination.mkdir()
            source.write_bytes(b"adapter archive payload")

            copied_path, copied_hash = persist_archive(source, destination)

            self.assertEqual(copied_path.read_bytes(), source.read_bytes())
            self.assertEqual(copied_hash, sha256_file(source))
            self.assertFalse((destination / "pilot.zip.tmp").exists())

    def test_persistence_fails_before_copy_when_destination_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "pilot.zip"
            source.write_bytes(b"adapter archive payload")
            with self.assertRaises(FileNotFoundError):
                persist_archive(source, Path(temporary) / "not-mounted")


if __name__ == "__main__":
    unittest.main()
