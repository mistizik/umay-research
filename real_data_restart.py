#!/usr/bin/env python3
"""Cross-process checkpoint test on local pilot text, not a model training harness."""
import argparse, hashlib, json, os, random, subprocess, sys
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel
from checkpoint_restart import atomic_save
from checkpoint_smoke import equal_tree
from verify_corpus import verify


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def input_identity(corpus, tokenizer):
    verify(corpus)
    return {'train_sha256': digest(corpus/'train.jsonl'), 'tokenizer_sha256': digest(tokenizer),
            'script_sha256': digest(Path(__file__)),
            'save_helper_sha256': digest(Path(__file__).with_name('checkpoint_restart.py')),
            'compare_helper_sha256': digest(Path(__file__).with_name('checkpoint_smoke.py')),
            'python':sys.version, 'torch':str(torch.__version__), 'transformers':transformers.__version__,
            'tokenizers':tokenizers.__version__}


def check_identity(saved, current):
    if saved != current: raise ValueError('Training inputs or script changed since checkpoint')


def setup(corpus, tokenizer_path):
    identity = input_identity(corpus, tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    with (corpus/'train.jsonl').open(encoding='utf8') as f: rows = [json.loads(line) for line in f]
    random.Random(42).shuffle(rows)
    batches=[]
    for row in rows:
        ids=tokenizer.encode(row['text'], add_special_tokens=False).ids
        if len(ids) < 2 or len(ids) > 1024 or tokenizer.decode(ids, skip_special_tokens=False) != row['text']: continue
        batches.append(torch.tensor([ids], dtype=torch.long))
        if len(batches)==8: break
    if len(batches)!=8: raise ValueError('Not enough losslessly encoded training documents')
    torch.use_deterministic_algorithms(True); torch.manual_seed(42)
    device=torch.device('cuda:0'); torch.cuda.init()
    free,total=torch.cuda.mem_get_info(device)
    if free < 6*1024**3: raise RuntimeError('At least 6 GiB free VRAM required')
    torch.cuda.set_per_process_memory_fraction(.8,device); torch.cuda.reset_peak_memory_stats(device)
    config=GPT2Config(vocab_size=tokenizer.get_vocab_size(), n_positions=1024, n_ctx=1024,
                      n_embd=768, n_layer=12, n_head=12, bos_token_id=None, eos_token_id=None)
    model=GPT2LMHeadModel(config).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003)
    return identity,batches,device,model,optimizer,free,total


def step(model, optimizer, batch, device):
    optimizer.zero_grad(set_to_none=True)
    batch=batch.to(device)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16): loss=model(input_ids=batch,labels=batch).loss
    if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite loss')
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in model.parameters()):
        raise RuntimeError('Non-finite gradient')
    optimizer.step()
    return float(loss.detach())


def run_phase(args):
    identity,batches,device,model,optimizer,free,total=setup(args.corpus,args.tokenizer)
    if args.phase == 'baseline':
        losses=[step(model,optimizer,batch,device) for batch in batches]
        atomic_save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'losses':losses[4:]},args.output/'baseline.pt')
    elif args.phase == 'interrupted':
        for batch in batches[:4]: step(model,optimizer,batch,device)
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state(device),'next_step':4,'identity':identity}
        atomic_save(state,args.output/'checkpoint.pt')
        os._exit(17)
    else:
        state=torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=True)
        check_identity(state['identity'],identity)
        if state['next_step'] != 4: raise ValueError('Unexpected checkpoint position')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng']); torch.cuda.set_rng_state(state['cuda_rng'],device)
        losses=[step(model,optimizer,batch,device) for batch in batches[state['next_step']:]]
        expected=torch.load(args.output/'baseline.pt',map_location='cpu',weights_only=True)
        matches={'model_match':equal_tree(expected['model'],model.state_dict()),
                 'optimizer_match':equal_tree(expected['optimizer'],optimizer.state_dict()),
                 'losses_match':expected['losses']==losses}
        if not all(matches.values()): raise RuntimeError('Resumed run differs from uninterrupted run')
        torch.cuda.synchronize(device)
        matches.update(identity,parameters=sum(p.numel() for p in model.parameters()),
                       sampled_documents=len(batches),content_tokens=sum(b.numel() for b in batches),
                       gpu=torch.cuda.get_device_name(device),gpu_free_before_bytes=free,gpu_total_bytes=total,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device),torch=str(torch.__version__),
                       cuda=torch.version.cuda,transformers=transformers.__version__,tokenizers=tokenizers.__version__)
        with (args.output/'result.json').open('x',encoding='utf8') as f: json.dump(matches,f,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True); p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=('baseline','interrupted','resume'),help=argparse.SUPPRESS)
    args=p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise SystemExit('CUDA with BF16 required')
    if args.phase: run_phase(args); return
    args.output.mkdir(parents=True,exist_ok=False)
    def child(phase):
        return subprocess.run([sys.executable,str(Path(__file__).resolve()),'--corpus',str(args.corpus.resolve()),
                               '--tokenizer',str(args.tokenizer.resolve()),'--output',str(args.output.resolve()),
                               '--phase',phase],check=False).returncode
    if child('baseline') != 0: raise RuntimeError('Baseline failed')
    if child('interrupted') != 17: raise RuntimeError('Expected abrupt exit did not occur')
    if child('resume') != 0: raise RuntimeError('Resume failed')
    result=json.loads((args.output/'result.json').read_text(encoding='utf8'))
    result.update(purpose='real pilot text cross-process restart test; not Umay or quality evaluation',
                  steps_before_checkpoint=4,steps_after_checkpoint=4,checkpoint_sha256=digest(args.output/'checkpoint.pt'))
    with (args.output/'smoke-report.json').open('x',encoding='utf8') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
