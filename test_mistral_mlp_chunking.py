import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from mistral_mlp_chunking import patch_mistral_mlp_chunking, restore_mistral_mlp_forwards


class GatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(7, 11)
        self.up_proj = nn.Linear(7, 11)
        self.down_proj = nn.Linear(11, 7)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class MistralMLPChunkingTest(unittest.TestCase):
    def test_outputs_and_gradients_match_full_mlp(self):
        torch.manual_seed(42)
        full = GatedMLP()
        chunked = copy.deepcopy(full)
        full_input = torch.randn(2, 13, 7, requires_grad=True)
        chunk_input = full_input.detach().clone().requires_grad_()

        full_output = full(full_input)
        full_output.square().mean().backward()
        patches = patch_mistral_mlp_chunking([SimpleNamespace(mlp=chunked)], 4)
        chunk_output = chunked(chunk_input)
        chunk_output.square().mean().backward()

        torch.testing.assert_close(chunk_output, full_output, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(chunk_input.grad, full_input.grad, rtol=1e-6, atol=1e-7)
        for actual, expected in zip(chunked.parameters(), full.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-6, atol=1e-7)
        restore_mistral_mlp_forwards(patches)
        torch.testing.assert_close(chunked(chunk_input.detach()), full(chunk_input.detach()))

    def test_rejects_invalid_chunk_and_layer(self):
        with self.assertRaises(ValueError):
            patch_mistral_mlp_chunking([], 0)
        with self.assertRaises(TypeError):
            patch_mistral_mlp_chunking([SimpleNamespace(mlp=nn.Linear(2, 2))], 4)


if __name__ == '__main__':
    unittest.main()
