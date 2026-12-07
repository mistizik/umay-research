"""Experimental token-axis checkpointing for Mistral gated MLPs."""
import types

import torch
from torch.utils.checkpoint import checkpoint


def patch_mistral_mlp_chunking(layers, chunk_tokens):
    if chunk_tokens < 1:
        raise ValueError('chunk_tokens must be positive')
    patches = []
    for layer in layers:
        mlp = getattr(layer, 'mlp', None)
        if mlp is None or not all(hasattr(mlp, name) for name in ('gate_proj', 'up_proj', 'down_proj', 'act_fn')):
            raise TypeError('each layer must contain a Mistral-style gated MLP')
        original = mlp.forward

        def chunked_forward(self, hidden_states, *, _original=original, _size=chunk_tokens):
            if not self.training or not hidden_states.requires_grad or hidden_states.shape[-2] <= _size:
                return _original(hidden_states)

            def forward_chunk(chunk):
                return self.down_proj(self.act_fn(self.gate_proj(chunk)) * self.up_proj(chunk))

            return torch.cat([
                checkpoint(forward_chunk, hidden_states[..., start:start + _size, :], use_reentrant=False)
                for start in range(0, hidden_states.shape[-2], _size)
            ], dim=-2)

        mlp.forward = types.MethodType(chunked_forward, mlp)
        patches.append((mlp, original))
    return patches


def restore_mistral_mlp_forwards(patches):
    for mlp, original in patches:
        mlp.forward = original
