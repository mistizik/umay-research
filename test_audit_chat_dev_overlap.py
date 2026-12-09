import unittest

from audit_chat_dev_overlap import compare


class ChatDevOverlapTests(unittest.TestCase):
    def test_counts_exact_near_and_too_short_separately(self):
        self.assertEqual(compare(
            ["merhaba", "ilan yalnız cuma günü açılır ve cumartesi kapanır"],
            ["merhaba", "ilan yalnız cuma günü açılır ve cumartesi kapanır başka bir gün açılmaz",
             "pazar günü bahçede fotoğraf çekmek mümkün mü"],
        ), {"train_user_turns": 2, "dev_user_turns": 3, "exact_dev_turns": 1,
            "near_dev_turns": 1, "too_short_for_near": 1})
