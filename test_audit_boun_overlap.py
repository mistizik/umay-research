import unittest

from audit_boun_overlap import best_containment


class BounOverlapAuditTest(unittest.TestCase):
    def test_returns_maximum_sentence_shingle_containment(self):
        index = {"a": {0, 1}, "b": {0}, "c": {0}, "x": {1}}
        self.assertEqual(best_containment({"a", "b", "c", "d"}, index), 0.75)

    def test_empty_sentence_has_zero_containment(self):
        self.assertEqual(best_containment(set(), {"a": {1}}), 0.0)


if __name__ == "__main__":
    unittest.main()
