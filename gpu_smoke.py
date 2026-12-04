#!/usr/bin/env python3
"""Perform a small real CUDA forward/backward/optimizer step, without training a model."""
import json
import torch


def main():
    if not torch.cuda.is_available(): raise SystemExit('CUDA is unavailable in this Python environment')
    torch.manual_seed(42)
    device=torch.device('cuda:0')
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    free,total=torch.cuda.mem_get_info(device)
    layer=torch.nn.Linear(128,128,device=device)
    before=layer.weight.detach().clone()
    optimizer=torch.optim.SGD(layer.parameters(),lr=0.01)
    inputs=torch.randn(32,128,device=device)
    loss=layer(inputs).square().mean()
    loss.backward();optimizer.step();torch.cuda.synchronize(device)
    if not torch.isfinite(loss).item() or torch.equal(before,layer.weight): raise SystemExit('GPU training step failed')
    print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(device),
      'total_bytes':total,'free_before_bytes':free,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
      'bf16_supported':torch.cuda.is_bf16_supported(),'finite_loss':True,'weights_updated':True},indent=2))

if __name__=='__main__':main()
