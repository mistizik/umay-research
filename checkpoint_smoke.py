#!/usr/bin/env python3
"""Test a same-process CUDA checkpoint resume on synthetic data; not Umay training."""
import argparse, hashlib, json, os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel


def equal_tree(a, b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict): return isinstance(b, dict) and a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a, (tuple,list)): return type(a)==type(b) and len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    loss=model(input_ids=batch,labels=batch).loss
    if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite loss')
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    device=torch.device('cuda:0');torch.cuda.init();torch.cuda.reset_peak_memory_stats(device)
    config=GPT2Config(vocab_size=1024,n_positions=64,n_ctx=64,n_embd=128,n_layer=4,n_head=4,
                      bos_token_id=None,eos_token_id=None)
    model=GPT2LMHeadModel(config).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0003)
    batches=torch.randint(0,config.vocab_size,(4,1,64),device='cpu')
    for i in range(2): step(model,optimizer,batches[i].to(device))
    checkpoint={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state(device),'batches':batches,'next_step':2}
    path=args.output/'checkpoint.pt'
    with path.open('xb') as f: torch.save(checkpoint,f)
    baseline_losses=[step(model,optimizer,batches[i].to(device)) for i in range(2,4)]
    baseline_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    baseline_optimizer=optimizer.state_dict()
    # Keep a CPU copy so the original optimizer can be released before reload.
    buffer=args.output/'baseline-optimizer.pt'
    with buffer.open('xb') as f: torch.save(baseline_optimizer,f)
    del checkpoint,baseline_optimizer,model,optimizer
    restored=torch.load(path,map_location='cpu',weights_only=True)
    model=GPT2LMHeadModel(config).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0003)
    model.load_state_dict(restored['model']);optimizer.load_state_dict(restored['optimizer'])
    torch.set_rng_state(restored['cpu_rng']);torch.cuda.set_rng_state(restored['cuda_rng'],device)
    resumed_losses=[step(model,optimizer,restored['batches'][i].to(device)) for i in range(restored['next_step'],4)]
    expected_optimizer=torch.load(buffer,map_location='cpu',weights_only=True)
    model_match=equal_tree(baseline_model,model.state_dict())
    optimizer_match=equal_tree(expected_optimizer,optimizer.state_dict())
    if not model_match or not optimizer_match or baseline_losses != resumed_losses:
        raise RuntimeError('Resumed trajectory differs from uninterrupted training')
    torch.cuda.synchronize(device)
    report={'purpose':'same-process synthetic checkpoint-resume test; not Umay training',
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'checkpoint_bytes':path.stat().st_size,'steps_before_checkpoint':2,'steps_after_checkpoint':2,
            'model_tensors_compared':len(baseline_model),'model_match':model_match,'optimizer_match':optimizer_match,
            'losses_match':baseline_losses==resumed_losses,'synthetic_batches_and_position_saved':True,
            'cpu_and_cuda_rng_saved':True,'deterministic_algorithms':True,
            'cublas_workspace_config':os.environ['CUBLAS_WORKSPACE_CONFIG'],
            'gpu':torch.cuda.get_device_name(device),'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
            'torch':torch.__version__,'cuda':torch.version.cuda,'transformers':transformers.__version__}
    (args.output/'smoke-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
