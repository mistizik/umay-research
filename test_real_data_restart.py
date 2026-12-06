import unittest
from real_data_restart import check_identity


class RealRestartTest(unittest.TestCase):
    def test_rejects_changed_data_tokenizer_or_script(self):
        identity={'train_sha256':'a','tokenizer_sha256':'b','script_sha256':'c'}
        check_identity(identity,dict(identity))
        for key in identity:
            changed=dict(identity); changed[key]+='x'
            with self.assertRaises(ValueError): check_identity(identity,changed)
