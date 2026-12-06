#!/usr/bin/env python3
"""Compare 3, repeated 3x3, and 9 Transformer layers on the same pilot text."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel
from tokenizer_lm_pilot import evaluate, load_diagnostic, prepare, select_training
from verify_corpus import verify


def digest(path):
    with path.open('rb') as file: return hashlib.file_digest(file, 'sha256').hexdigest()


def build(mode, seed):
    if mode not in ('shallow3', 'shared3x3', 'deep9'): raise ValueError('unknown architecture')
    torch.manual_seed(seed)
    layers=3 if mode == 'shallow3' else 9
    config=GPT2Config(vocab_size=8000, n_positions=1024, n_ctx=1024, n_embd=256,
                      n_layer=layers, n_head=4, bos_token_id=None, eos_token_id=None, use_cache=False)
    model=GPT2LMHeadModel(config)
    if mode == 'shared3x3':
        blocks=model.transformer.h
        for i in range(3,9): blocks[i]=blocks[i % 3]
        assert len({id(block) for block in blocks}) == 3
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,required=True)
    p.add_argument('--diagnostic',type=Path,required=True)
    p.add_argument('--mode',choices=('shallow3','shared3x3','deep9'),required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    verify(args.corpus)
    manifest=json.loads((args.corpus/'manifest.json').read_text(encoding='utf8'))
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size()!=8000 or tokenizer.token_to_id('[UNK]') is None:
        raise ValueError('Expected the fixed 8000-token pilot tokenizer')
    models={'bpe':tokenizer}
    with (args.corpus/'train.jsonl').open(encoding='utf8') as f:
        train,train_excluded=prepare((json.loads(line) for line in f),models)
    with (args.corpus/'validation.jsonl').open(encoding='utf8') as f:
        validation,validation_excluded=prepare((json.loads(line) for line in f),models)
    diagnostic_rows,diagnostic_sha=load_diagnostic(args.diagnostic,manifest)
    diagnostic,diagnostic_excluded=prepare(diagnostic_rows,models)
    train=select_training(train,args.steps,args.seed)
    if not validation or not diagnostic: raise ValueError('No usable evaluation rows')
    device=torch.device('cuda:0');torch.cuda.init()
    free,total=torch.cuda.mem_get_info(device)
    if free < 6*1024**3: raise RuntimeError('At least 6 GiB free VRAM required')
    torch.cuda.set_per_process_memory_fraction(.8,device)
    torch.cuda.reset_peak_memory_stats(device)
    model=build(args.mode,args.seed).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003)
    bos=tokenizer.token_to_id('[UNK]')
    first=model.transformer.wte.weight.detach().clone()
    losses=[]; tokens=0
    torch.cuda.synchronize(device); started=time.perf_counter()
    for row in train:
        ids=row['ids']['bpe']; inputs=torch.tensor([[bos]+ids],dtype=torch.long,device=device)
        optimizer.zero_grad(set_to_none=True)
        loss=model(input_ids=inputs,labels=inputs).loss
        if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite training loss')
        loss.backward(); optimizer.step()
        losses.append(float(loss.detach())); tokens+=len(ids)
    torch.cuda.synchronize(device); seconds=time.perf_counter()-started
    if torch.equal(first,model.transformer.wte.weight): raise RuntimeError('No embedding update')
    result={'purpose':'exploratory depth-sharing comparison; not Umay quality or architecture selection',
            'mode':args.mode,'seed':args.seed,'steps':args.steps,'train_documents':len(train),
            'train_content_tokens':tokens,'train_excluded':train_excluded,
            'validation_documents':len(validation),'validation_excluded':validation_excluded,
            'diagnostic_documents':len(diagnostic),'diagnostic_excluded':diagnostic_excluded,
            'train_sha256':manifest['files_sha256']['train.jsonl'],
            'validation_sha256':manifest['files_sha256']['validation.jsonl'],
            'diagnostic_sha256':diagnostic_sha,'tokenizer_sha256':digest(args.tokenizer),
            'script_sha256':digest(Path(__file__)),'evaluation_helper_sha256':digest(Path(__file__).with_name('tokenizer_lm_pilot.py')),
            'unique_parameters':sum(p.numel() for p in model.parameters()),
            'executed_blocks':len(model.transformer.h),
            'unique_blocks':len({id(block) for block in model.transformer.h}),
            'train_seconds':round(seconds,3),'first_loss':losses[0],'last_loss':losses[-1],
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),
            'gpu_free_before_bytes':free,'gpu_total_bytes':total,'gpu':torch.cuda.get_device_name(device),
            'torch':str(torch.__version__),'cuda':torch.version.cuda,
            'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,
            'validation':evaluate(model,validation,'bpe',bos,device),
            'diagnostic':evaluate(model,diagnostic,'bpe',bos,device)}
    with args.output.open('x',encoding='utf8') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
