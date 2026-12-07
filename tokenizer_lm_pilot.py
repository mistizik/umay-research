#!/usr/bin/env python3
"""Exploratory small-model comparison on identical documents, not a final benchmark."""
import argparse, gc, hashlib, json, math, random, time
from collections import defaultdict
from pathlib import Path
import torch
import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel
from diagnostic_io import load_diagnostic
from verify_corpus import verify

TOKENIZER_VOCAB_SIZE = 8000
MODEL_BOS_ID = TOKENIZER_VOCAB_SIZE
MODEL_DOCUMENT_BOUNDARY_ID = TOKENIZER_VOCAB_SIZE + 1
MODEL_VOCAB_SIZE = TOKENIZER_VOCAB_SIZE + 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(rows, models, max_tokens=1023):
    selected, excluded = [], 0
    for row in rows:
        text = row['text']
        encoded = {name: model.encode(text, add_special_tokens=False).ids for name, model in models.items()}
        if not text or any(not encoded[name] or len(encoded[name]) > max_tokens or
                           model.token_to_id('[UNK]') in encoded[name] or
                           model.decode(encoded[name], skip_special_tokens=False) != text
                           for name, model in models.items()):
            excluded += 1
            continue
        selected.append({'ids': encoded, 'bytes': len(text.encode('utf8')),
                         'group': row['language'] + ':' + row['kind']})
    return selected, excluded


def evaluate(model, rows, name, bos, device):
    groups = defaultdict(lambda: {'documents': 0, 'bytes': 0, 'tokens': 0, 'negative_log_likelihood': 0.0})
    model.eval()
    with torch.inference_mode():
        for row in rows:
            ids = row['ids'][name]
            inputs = torch.tensor([[bos] + ids], dtype=torch.long, device=device)
            loss = model(input_ids=inputs, labels=inputs).loss
            if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite validation loss')
            group = groups[row['group']]
            group['documents'] += 1
            group['bytes'] += row['bytes']
            group['tokens'] += len(ids)
            group['negative_log_likelihood'] += float(loss) * len(ids)
    for group in groups.values():
        group['bits_per_byte'] = group['negative_log_likelihood'] / (math.log(2) * group['bytes'])
    return dict(groups)


def select_training(rows, steps, seed):
    if steps < 1 or steps > len(rows): raise ValueError('Steps must be between 1 and the number of shared training documents')
    selected = list(rows)
    random.Random(seed).shuffle(selected)
    return selected[:steps]


def select_fixed_bytes(rows, target_bytes, seed):
    if target_bytes < 1: raise ValueError('Target bytes must be positive')
    candidates = list(rows)
    random.Random(seed).shuffle(candidates)
    selected, consumed = [], 0
    for row in candidates:
        size = row['bytes']
        if size < 1: raise ValueError('Training document byte count must be positive')
        if consumed + size <= target_bytes:
            selected.append(row)
            consumed += size
    if not selected: raise ValueError('Target bytes are smaller than every shared training document')
    return selected, consumed


def pack_fixed_tokens(rows, name, steps, block_tokens=1023, boundary=MODEL_DOCUMENT_BOUNDARY_ID):
    if steps < 1: raise ValueError('Steps must be positive')
    required = steps * block_tokens
    stream, documents = [], 0
    source_bytes = 0
    for row in rows:
        token_ids = row['ids'][name]
        remaining = required - len(stream)
        if remaining <= 0: break
        taken = token_ids[:remaining]
        stream.extend(taken)
        documents += 1
        source_bytes += row['bytes']
        if len(taken) == len(token_ids) and len(stream) < required:
            stream.append(boundary)
        if len(stream) >= required: break
        if len(taken) < len(token_ids): break
    if len(stream) < required: raise ValueError(f'Insufficient shared training tokens for {name}')
    blocks = [{'ids': {name: stream[offset:offset+block_tokens]}}
              for offset in range(0, required, block_tokens)]
    assert len(blocks) == steps and all(len(row['ids'][name]) == block_tokens for row in blocks)
    return blocks, documents, source_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--tokenizers', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=100, help='Optimizer steps per tokenizer')
    p.add_argument('--budget-mode', choices=['document_steps', 'fixed_tokens', 'fixed_bytes'], default='document_steps')
    p.add_argument('--target-bytes', type=int, help='Raw UTF-8 training-byte budget for fixed_bytes mode')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--diagnostic', type=Path, help='Optional complete external diagnostic directory')
    args = p.parse_args()
    if args.budget_mode == 'fixed_bytes' and (args.target_bytes is None or args.target_bytes < 1):
        p.error('--budget-mode fixed_bytes requires a positive --target-bytes')
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    verify(args.corpus)
    names = ('bpe', 'wordpiece', 'unigram')
    paths = {name: args.tokenizers / (name+'.json') for name in names}
    models = {name: Tokenizer.from_file(str(path)) for name, path in paths.items()}
    if any(m.get_vocab_size() != TOKENIZER_VOCAB_SIZE or m.token_to_id('[UNK]') is None for m in models.values()):
        raise SystemExit('All tokenizers must have 8000 tokens and [UNK]')
    splits = {}
    for split in ('train', 'validation'):
        with (args.corpus/(split+'.jsonl')).open(encoding='utf8') as f:
            splits[split] = prepare((json.loads(line) for line in f), models,
                                    max_tokens=1022 if split == 'train' else 1023)
    train, train_excluded = splits['train']
    validation, validation_excluded = splits['validation']
    manifest = json.loads((args.corpus/'manifest.json').read_text(encoding='utf8'))
    diagnostic = None
    if args.diagnostic:
        rows, diagnostic_hash = load_diagnostic(args.diagnostic, manifest)
        diagnostic, diagnostic_excluded = prepare(rows, models)
        if not diagnostic: raise SystemExit('No shared diagnostic documents')
    if not validation: raise SystemExit('Insufficient shared validation documents')
    if not train: raise SystemExit('No shared training documents')
    train = (select_training(train, args.steps, args.seed) if args.budget_mode == 'document_steps'
             else select_training(train, len(train), args.seed))
    fixed_byte_train = (select_fixed_bytes(train, args.target_bytes, args.seed)[0]
                        if args.budget_mode == 'fixed_bytes' else None)
    device = torch.device('cuda:0')
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(0.8, device)
    report = {'purpose': 'single-seed exploratory same-document pilot; not tokenizer selection or final model',
              'script_sha256': digest(Path(__file__)), 'train_sha256': manifest['files_sha256']['train.jsonl'],
              'validation_sha256': manifest['files_sha256']['validation.jsonl'],
              'tokenizer_sha256': {name: digest(path) for name, path in paths.items()},
              'train_documents': len(train), 'validation_documents': len(validation),
              'train_excluded': train_excluded, 'validation_excluded': validation_excluded,
              'steps_per_model': args.steps if args.budget_mode != 'fixed_bytes' else None,
              'budget_mode': args.budget_mode,
              'target_train_sequence_tokens_per_model': args.steps * 1024 if args.budget_mode == 'fixed_tokens' else None,
              'target_train_prediction_tokens_per_model': args.steps * 1023 if args.budget_mode == 'fixed_tokens' else None,
              'target_train_bytes_per_model': args.target_bytes if args.budget_mode == 'fixed_bytes' else None,
              'seed': args.seed, 'batch_size': 1, 'max_content_tokens': 1022,
              'tokenizer_vocab_size': TOKENIZER_VOCAB_SIZE, 'model_vocab_size': MODEL_VOCAB_SIZE,
              'model_bos_id': MODEL_BOS_ID, 'model_document_boundary_id': MODEL_DOCUMENT_BOUNDARY_ID,
              'learning_rate': 0.0003, 'gpu': torch.cuda.get_device_name(device), 'torch': torch.__version__,
              'cuda': torch.version.cuda, 'transformers': transformers.__version__, 'tokenizers': tokenizers.__version__,
              'results': {}}
    if diagnostic is not None:
        report['diagnostic'] = {'sha256': diagnostic_hash, 'documents': len(diagnostic), 'excluded': diagnostic_excluded}
    with args.output.open('x', encoding='utf8') as f:
        for name in names:
            torch.manual_seed(args.seed)
            torch.cuda.reset_peak_memory_stats(device)
            config = GPT2Config(vocab_size=MODEL_VOCAB_SIZE, n_positions=1024, n_ctx=1024, n_embd=256,
                                n_layer=4, n_head=4, bos_token_id=MODEL_BOS_ID,
                                eos_token_id=MODEL_DOCUMENT_BOUNDARY_ID)
            model = GPT2LMHeadModel(config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
            bos = MODEL_BOS_ID
            if args.budget_mode == 'fixed_tokens':
                model_train, documents_used, source_bytes_used = pack_fixed_tokens(train, name, args.steps)
            elif args.budget_mode == 'fixed_bytes':
                model_train = fixed_byte_train
                documents_used = len(model_train)
                source_bytes_used = sum(row['bytes'] for row in model_train)
            else:
                model_train, documents_used = train, len(train)
                source_bytes_used = sum(row['bytes'] for row in model_train)
            model.train()
            started = time.perf_counter()
            train_tokens = train_sequence_tokens = train_prediction_tokens = 0
            for row in model_train:
                ids = row['ids'][name]
                train_ids = (ids if args.budget_mode == 'fixed_tokens'
                             else ids + [MODEL_DOCUMENT_BOUNDARY_ID])
                inputs = torch.tensor([[bos] + train_ids], dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = model(input_ids=inputs, labels=inputs).loss
                if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite training loss')
                loss.backward()
                optimizer.step()
                train_tokens += sum(token not in (MODEL_BOS_ID, MODEL_DOCUMENT_BOUNDARY_ID) for token in train_ids)
                train_sequence_tokens += len(inputs[0])
                train_prediction_tokens += len(train_ids)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            groups = evaluate(model, validation, name, bos, device)
            report['results'][name] = {'parameters': sum(p.numel() for p in model.parameters()),
                                       'train_tokens': train_tokens, 'train_sequence_tokens': train_sequence_tokens,
                                       'train_prediction_tokens': train_prediction_tokens,
                                       'train_source_bytes': source_bytes_used,
                                       'train_source_bytes_exact': args.budget_mode != 'fixed_tokens',
                                       'train_documents_consumed': documents_used,
                                       'optimizer_steps': len(model_train),
                                       'train_seconds': round(elapsed, 3),
                                       'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                                       'groups': groups}
            if diagnostic is not None:
                report['results'][name]['diagnostic_groups'] = evaluate(model, diagnostic, name, bos, device)
            print(name, 'done', flush=True)
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
