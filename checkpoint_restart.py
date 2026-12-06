#!/usr/bin/env python3
"""Test recovery in a new CUDA process after an abrupt post-save exit."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import checkpoint_smoke
import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel


def atomic_save(value, path):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('xb') as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.link(temp,path)
    temp.unlink()
    directory=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(directory)
    finally: os.close(directory)


def setup():
    torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    device=torch.device('cuda:0');torch.cuda.init();torch.cuda.reset_peak_memory_stats(device)
    config=GPT2Config(vocab_size=1024,n_positions=64,n_ctx=64,n_embd=128,n_layer=4,n_head=4,
                      bos_token_id=None,eos_token_id=None)
    model=GPT2LMHeadModel(config).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0003)
    batches=torch.randint(0,config.vocab_size,(4,1,64),device='cpu')
    return device,model,optimizer,batches


def baseline(output):
    device,model,optimizer,batches=setup()
    losses=[checkpoint_smoke.step(model,optimizer,batches[i].to(device)) for i in range(4)]
    atomic_save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'losses':losses[2:]},output/'baseline.pt')


def interrupted(output):
    device,model,optimizer,batches=setup()
    for i in range(2): checkpoint_smoke.step(model,optimizer,batches[i].to(device))
    state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),
           'cuda_rng':torch.cuda.get_rng_state(device),'batches':batches,'next_step':2}
    atomic_save(state,output/'checkpoint.pt')
    os._exit(17)


def resume(output):
    device,model,optimizer,_=setup()
    state=torch.load(output/'checkpoint.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng'],device)
    losses=[checkpoint_smoke.step(model,optimizer,state['batches'][i].to(device)) for i in range(state['next_step'],4)]
    reference=torch.load(output/'baseline.pt',map_location='cpu',weights_only=True)
    matches={'model_match':checkpoint_smoke.equal_tree(reference['model'],model.state_dict()),
             'optimizer_match':checkpoint_smoke.equal_tree(reference['optimizer'],optimizer.state_dict()),
             'losses_match':reference['losses']==losses}
    if not all(matches.values()): raise RuntimeError('Restarted trajectory differs from baseline')
    torch.cuda.synchronize(device)
    matches.update(gpu=torch.cuda.get_device_name(device),peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__)
    with (output/'resume-result.json').open('x',encoding='utf8') as f: json.dump(matches,f,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=('baseline','interrupted','resume'),help=argparse.SUPPRESS)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    if args.phase:
        {'baseline':baseline,'interrupted':interrupted,'resume':resume}[args.phase](args.output)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    script=Path(__file__).resolve()
    def child(phase): return subprocess.run([sys.executable,str(script),'--output',str(args.output.resolve()),'--phase',phase],check=False).returncode
    if child('baseline') != 0: raise RuntimeError('Baseline process failed')
    exit_code=child('interrupted')
    if exit_code != 17: raise RuntimeError('Expected abrupt exit did not occur')
    if child('resume') != 0: raise RuntimeError('Resume process failed')
    result=json.loads((args.output/'resume-result.json').read_text(encoding='utf8'))
    result.update(purpose='synthetic cross-process post-save abrupt-exit test; not Umay training',
                  interrupted_exit_code=exit_code,steps_before_checkpoint=2,steps_after_checkpoint=2,
                  checkpoint_sha256=hashlib.sha256((args.output/'checkpoint.pt').read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                  helper_sha256=hashlib.sha256(Path(checkpoint_smoke.__file__).read_bytes()).hexdigest())
    with (args.output/'smoke-report.json').open('x',encoding='utf8') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
