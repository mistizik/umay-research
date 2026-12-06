import unittest
from depth_sharing_pilot import build


class DepthSharingTest(unittest.TestCase):
    def test_shared_model_reuses_exactly_three_blocks(self):
        shallow=build('shallow3',42)
        shared=build('shared3x3',42)
        deep=build('deep9',42)
        self.assertEqual([len({id(b) for b in m.transformer.h}) for m in (shallow,shared,deep)],[3,3,9])
        self.assertIs(shared.transformer.h[0],shared.transformer.h[3])
        self.assertIs(shared.transformer.h[0],shared.transformer.h[6])
        self.assertLess(sum(p.numel() for p in shared.parameters()),sum(p.numel() for p in deep.parameters()))
        self.assertEqual(sum(p.numel() for p in shared.parameters()),sum(p.numel() for p in shallow.parameters()))
