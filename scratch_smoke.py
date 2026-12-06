#!/usr/bin/env python3
"""Short CUDA training-path test with a local candidate tokenizer; not Umay."""
import argparse, hashlib, json, random, shutil, time
from pathlib import Path
import torch
import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel
from verify_corpus import verify


def encode_rows(tokenizer, rows, limit=128):
    encoded = []
    for row in rows:
        ids = tokenizer.encode(row['text'], add_special_tokens=False).ids[:limit]
        if len(ids) >= 2: encoded.append(ids)
    return encoded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA is required')
    verify(args.corpus)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    with (args.corpus/'train.jsonl').open(encoding='utf8') as f: train = encode_rows(tokenizer, (json.loads(line) for line in f))
    with (args.corpus/'validation.jsonl').open(encoding='utf8') as f: validation = encode_rows(tokenizer, (json.loads(line) for line in f))
    if len(train) < 20 or len(validation) < 1: raise SystemExit('Not enough usable documents')
    random.Random(42).shuffle(train)
    config = GPT2Config(vocab_size=tokenizer.get_vocab_size(), n_positions=128, n_ctx=128,
                        n_embd=256, n_layer=4, n_head=4, bos_token_id=None, eos_token_id=None)
    device = torch.device('cuda:0')
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    started = time.perf_counter()
    model = GPT2LMHeadModel(config).to(device)
    before = model.transformer.wte.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    losses = []
    model.train()
    for ids in train[:20]:
        inputs = torch.tensor([ids], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=inputs, labels=inputs).loss
        if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite training loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in model.parameters()):
            raise RuntimeError('Non-finite gradient')
        optimizer.step()
        losses.append(float(loss.detach()))
    if torch.equal(before, model.transformer.wte.weight): raise RuntimeError('No embedding weight changed')
    model.eval()
    inputs = torch.tensor([validation[0]], dtype=torch.long, device=device)
    with torch.inference_mode(): reference = model(input_ids=inputs).logits.cpu()
    training_peak = torch.cuda.max_memory_allocated(device)
    model.save_pretrained(args.output, safe_serialization=True)
    shutil.copyfile(args.tokenizer, args.output/'tokenizer.json')
    restored = GPT2LMHeadModel.from_pretrained(args.output, local_files_only=True).to(device).eval()
    with torch.inference_mode(): actual = restored(input_ids=inputs).logits.cpu()
    if not torch.isfinite(actual).all().item() or not torch.allclose(reference, actual, atol=1e-6, rtol=1e-5):
        raise RuntimeError('Reloaded model output differs')
    torch.cuda.synchronize(device)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(args.tokenizer) != digest(args.output/'tokenizer.json'): raise RuntimeError('Tokenizer copy differs')
    manifest = json.loads((args.corpus/'manifest.json').read_text(encoding='utf8'))
    report = {'purpose': 'small scratch training-path test; not Umay or a quality evaluation',
              'train_sha256': manifest['files_sha256']['train.jsonl'],
              'validation_sha256': manifest['files_sha256']['validation.jsonl'],
              'tokenizer_sha256': digest(args.tokenizer), 'weights_sha256': digest(args.output/'model.safetensors'),
              'script_sha256': digest(Path(__file__)), 'config_sha256': digest(args.output/'config.json'),
              'steps': len(losses), 'max_tokens_per_document': 128, 'training_documents': len(train),
              'validation_documents': len(validation), 'validation_checked_documents': 1,
              'seed': 42, 'learning_rate': 0.0003, 'trainable_parameters': sum(p.numel() for p in model.parameters()),
              'training_losses': losses, 'weights_updated': True, 'reload_logits_match': True,
              'gpu': torch.cuda.get_device_name(device), 'gpu_total_bytes': total, 'gpu_free_before_bytes': free,
              'training_peak_allocated_bytes': training_peak,
              'peak_allocated_including_reload_bytes': torch.cuda.max_memory_allocated(device),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'elapsed_seconds': round(time.perf_counter()-started, 2),
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'transformers': transformers.__version__,
              'tokenizers': tokenizers.__version__}
    (args.output/'smoke-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
