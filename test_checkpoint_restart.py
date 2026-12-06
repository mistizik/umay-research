import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import torch
from checkpoint_restart import atomic_save


class RestartTest(unittest.TestCase):
    def test_partial_write_does_not_publish_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp);path=root/'checkpoint.pt'
            def fail(value, file):
                file.write(b'partial')
                raise OSError('simulated write failure')
            with patch('checkpoint_restart.torch.save',side_effect=fail):
                with self.assertRaises(OSError): atomic_save({'step':2},path)
            self.assertFalse(path.exists())
            self.assertTrue((root/'checkpoint.pt.tmp').exists())

    def test_atomic_save_does_not_replace_existing_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp);path=root/'checkpoint.pt'
            atomic_save({'step':torch.tensor(2)},path)
            before=path.read_bytes()
            self.assertFalse((root/'checkpoint.pt.tmp').exists())
            with self.assertRaises(FileExistsError): atomic_save({'step':torch.tensor(9)},path)
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(torch.load(path,weights_only=True)['step'].item(),2)
