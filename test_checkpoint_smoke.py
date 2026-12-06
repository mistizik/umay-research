import unittest
import torch
from checkpoint_smoke import equal_tree


class CheckpointTest(unittest.TestCase):
    def test_compares_nested_optimizer_state(self):
        a={'state':{0:{'step':torch.tensor(2),'moment':torch.tensor([1.0,2.0])}},'groups':[{'lr':0.001}]}
        b={'state':{0:{'step':torch.tensor(2),'moment':torch.tensor([1.0,2.0])}},'groups':[{'lr':0.001}]}
        self.assertTrue(equal_tree(a,b))
        b['state'][0]['moment'][1]=3
        self.assertFalse(equal_tree(a,b))
        self.assertFalse(equal_tree(a,{'state':{}}))
        self.assertFalse(equal_tree(torch.tensor([1]),torch.tensor([1.0])))
