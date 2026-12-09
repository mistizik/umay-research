#!/usr/bin/env python3
"""Exploratory small-model comparison on identical documents, not a final benchmark."""
import argparse, gc, hashlib, json, math, random, time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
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


class SentencePieceBackend:
    def __init__(self, processor):
        self.processor = processor

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=self.processor.encode(text, out_type=int))

    def token_to_id(self, token):
        return self.processor.unk_id() if token == '[UNK]' else None

    def get_vocab_size(self):
        return self.processor.get_piece_size()

    def decode(self, ids, skip_special_tokens=False):
        return self.processor.decode(ids)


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
            group.setdefault('document_bits_per_byte', []).append(
                float(loss) * len(ids) / (math.log(2) * row['bytes']))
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
    p.add_argument('--fit-corpus', type=Path, required=True, help='Corpus used to train candidate tokenizer files')
    candidates = p.add_mutually_exclusive_group(required=True)
    candidates.add_argument('--tokenizers', type=Path)
    candidates.add_argument('--bpe-fit', type=Path, action='append', help='Compare two or more BPE fit directories by vocabulary size')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=100, help='Optimizer steps per tokenizer')
    p.add_argument('--budget-mode', choices=['document_steps', 'fixed_tokens', 'fixed_bytes'], default='document_steps')
    p.add_argument('--target-bytes', type=int, help='Raw UTF-8 training-byte budget for fixed_bytes mode')
    p.add_argument('--sentencepiece-model', type=Path, help='Optional verified SentencePiece model to include as a fourth candidate')
    p.add_argument('--sentencepiece-report', type=Path, help='Reproducibility report for --sentencepiece-model')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--diagnostic', type=Path, help='Optional complete external diagnostic directory')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--block-tokens', type=int, default=1023, help='Content tokens per fixed-token training block')
    args = p.parse_args()
    if not 1 <= args.block_tokens <= 1023:
        p.error('--block-tokens must be between 1 and 1023')
    if args.budget_mode == 'fixed_bytes' and (args.target_bytes is None or args.target_bytes < 1):
        p.error('--budget-mode fixed_bytes requires a positive --target-bytes')
    if args.device == 'cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA requested but unavailable')
    device = torch.device('cuda:0' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    verify(args.corpus)
    verify(args.fit_corpus)
    names = ('bpe', 'wordpiece', 'unigram')
    paths = {name: args.tokenizers / (name+'.json') for name in names} if args.tokenizers else {}
    fit_paths = {name: args.tokenizers/'sonuclar.json' for name in paths}
    if args.bpe_fit:
        if len(args.bpe_fit) < 2 or args.sentencepiece_model or args.sentencepiece_report:
            p.error('--bpe-fit requires at least two directories and excludes SentencePiece')
        for directory in args.bpe_fit:
            path = directory/'bpe.json'
            name = f'bpe-{Tokenizer.from_file(str(path)).get_vocab_size()}'
            if name in paths:
                p.error('--bpe-fit requires distinct vocabulary sizes')
            paths[name], fit_paths[name] = path, directory/'sonuclar.json'
    models = {name: Tokenizer.from_file(str(path)) for name, path in paths.items()}
    if (args.sentencepiece_model is None) != (args.sentencepiece_report is None):
        p.error('--sentencepiece-model and --sentencepiece-report must be provided together')
    fit_manifest = json.loads((args.fit_corpus/'manifest.json').read_text(encoding='utf8'))
    for name, path in paths.items():
        fit_report = json.loads(fit_paths[name].read_text(encoding='utf8'))
        fit_meta = fit_report.get('metadata', {})
        if (fit_meta.get('train_sha256') != fit_manifest['files_sha256']['train.jsonl'] or
            fit_meta.get('eval_sha256') != fit_manifest['files_sha256']['validation.jsonl']):
            raise RuntimeError('Tokenizer fit report does not match fit corpus')
        if fit_report.get('bpe' if args.bpe_fit else name, {}).get('tokenizer_sha256') != digest(path):
            raise RuntimeError(f'{name} tokenizer does not match fit report')
    sentencepiece_report = None
    if args.sentencepiece_model:
        import sentencepiece as spm
        sentencepiece_report = json.loads(args.sentencepiece_report.read_text(encoding='utf8'))
        if (sentencepiece_report.get('train_jsonl_sha256') != fit_manifest['files_sha256']['train.jsonl'] or
                sentencepiece_report.get('validation_sha256') != fit_manifest['files_sha256']['validation.jsonl'] or
                sentencepiece_report.get('models', {}).get('first', {}).get('model_sha256') != digest(args.sentencepiece_model) or
                not sentencepiece_report.get('same_piece_ids_and_scores') or
                not sentencepiece_report.get('same_canonical_model')):
            raise RuntimeError('SentencePiece model does not match its verified fit report and corpus')
        models['sentencepiece_unigram'] = SentencePieceBackend(
            spm.SentencePieceProcessor(model_file=str(args.sentencepiece_model)))
    if any((not args.bpe_fit and m.get_vocab_size() != TOKENIZER_VOCAB_SIZE) or
           m.token_to_id('[UNK]') is None for m in models.values()):
        raise SystemExit('Tokenizers need an unknown-token ID and the standard comparison needs 8000 tokens')
    largest_vocab = max(m.get_vocab_size() for m in models.values())
    fit_train_hashes, fit_validation_hashes = set(), set()
    for split, destination in (('train', fit_train_hashes), ('validation', fit_validation_hashes)):
        with (args.fit_corpus/(split+'.jsonl')).open(encoding='utf8') as f:
            destination.update(json.loads(line)['sha256_normalized'] for line in f)
    fit_hashes = fit_train_hashes | fit_validation_hashes
    splits = {}
    validation_fit_overlap_excluded = 0
    model_validation_hashes = set()
    for split in ('train', 'validation'):
        with (args.corpus/(split+'.jsonl')).open(encoding='utf8') as f:
            raw = [json.loads(line) for line in f]
        if split == 'validation':
            before = len(raw)
            raw = [row for row in raw if row['sha256_normalized'] not in fit_hashes]
            validation_fit_overlap_excluded = before - len(raw)
            model_validation_hashes = {row['sha256_normalized'] for row in raw}
        splits[split] = prepare(raw, models, max_tokens=1022 if split == 'train' else 1023)
    train, train_excluded = splits['train']
    validation, validation_excluded = splits['validation']
    manifest = json.loads((args.corpus/'manifest.json').read_text(encoding='utf8'))
    with (args.corpus/'train.jsonl').open(encoding='utf8') as f:
        model_train_hashes = {json.loads(line)['sha256_normalized'] for line in f}
    with (args.corpus/'test.jsonl').open(encoding='utf8') as f:
        test_hashes = {json.loads(line)['sha256_normalized'] for line in f}
    if test_hashes & fit_hashes:
        raise RuntimeError('Model test split overlaps tokenizer-fit text; choose another evaluation corpus')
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
    if device.type == 'cuda':
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(0.8, device)
    report = {'purpose': 'single-seed exploratory same-document pilot; not tokenizer selection or final model',
              'script_sha256': digest(Path(__file__)), 'train_sha256': manifest['files_sha256']['train.jsonl'],
              'validation_sha256': manifest['files_sha256']['validation.jsonl'],
              'tokenizer_fit': {**({'report_sha256': digest(fit_paths['bpe'])} if not args.bpe_fit else
                                    {'report_sha256_by_candidate': {name: digest(path) for name, path in fit_paths.items()}}),
                                'train_sha256': fit_meta['train_sha256'],
                                'validation_sha256': fit_meta['eval_sha256'],
                                **({'sentencepiece_report_sha256': digest(args.sentencepiece_report),
                                    'sentencepiece_training_script_sha256': sentencepiece_report.get('script_sha256')}
                                   if sentencepiece_report else {})},
              'exact_text_overlap_with_tokenizer_fit': {
                  'model_train_vs_fit_train': len(model_train_hashes & fit_train_hashes),
                  'model_train_vs_fit_validation': len(model_train_hashes & fit_validation_hashes),
                  'model_validation_vs_fit_train_after_filter': len(model_validation_hashes & fit_train_hashes),
                  'model_validation_vs_fit_validation_after_filter': len(model_validation_hashes & fit_validation_hashes),
                  'model_validation_excluded_vs_fit_train_or_validation': validation_fit_overlap_excluded,
                  'model_test_vs_fit_train_or_validation': len(test_hashes & fit_hashes)},
              'tokenizer_sha256': {**{name: digest(path) for name, path in paths.items()},
                                   **({'sentencepiece_unigram': digest(args.sentencepiece_model)} if args.sentencepiece_model else {})},
              'train_documents': len(train), 'validation_documents': len(validation),
              'validation_fit_overlap_excluded': validation_fit_overlap_excluded,
              'train_excluded': train_excluded, 'validation_excluded': validation_excluded,
              'steps_per_model': args.steps if args.budget_mode != 'fixed_bytes' else None,
              'budget_mode': args.budget_mode,
              'target_train_sequence_tokens_per_model': args.steps * (args.block_tokens + 1) if args.budget_mode == 'fixed_tokens' else None,
              'target_train_prediction_tokens_per_model': args.steps * args.block_tokens if args.budget_mode == 'fixed_tokens' else None,
              'target_train_bytes_per_model': args.target_bytes if args.budget_mode == 'fixed_bytes' else None,
              'seed': args.seed, 'batch_size': 1, 'max_content_tokens': 1022,
              'tokenizer_vocab_size': None if args.bpe_fit else TOKENIZER_VOCAB_SIZE,
              'model_vocab_size': None if args.bpe_fit else MODEL_VOCAB_SIZE,
              'model_bos_id': None if args.bpe_fit else MODEL_BOS_ID,
              'model_document_boundary_id': None if args.bpe_fit else MODEL_DOCUMENT_BOUNDARY_ID,
              'learning_rate': 0.0003, 'device': str(device),
              'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
              'torch': torch.__version__, 'cuda': torch.version.cuda if device.type == 'cuda' else None,
              'transformers': transformers.__version__, 'tokenizers': tokenizers.__version__,
              'sentencepiece': __import__('sentencepiece').__version__ if args.sentencepiece_model else None,
              'results': {}}
    if diagnostic is not None:
        report['diagnostic'] = {'sha256': diagnostic_hash, 'documents': len(diagnostic), 'excluded': diagnostic_excluded}
    with args.output.open('x', encoding='utf8') as f:
        for name in models:
            torch.manual_seed(args.seed)
            if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
            bos = models[name].get_vocab_size()
            boundary = bos + 1
            # A tied vocabulary adds 256 weights per token; an MLP unit adds 513 per layer.
            inner = 1024 + round((largest_vocab - bos) * 256 / (4 * 513))
            config = GPT2Config(vocab_size=bos + 2, n_positions=1024, n_ctx=1024, n_embd=256,
                                n_layer=4, n_head=4, n_inner=inner, bos_token_id=bos, eos_token_id=boundary)
            model = GPT2LMHeadModel(config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
            if args.budget_mode == 'fixed_tokens':
                model_train, documents_used, source_bytes_used = pack_fixed_tokens(
                    train, name, args.steps, block_tokens=args.block_tokens, boundary=boundary)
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
                             else ids + [boundary])
                inputs = torch.tensor([[bos] + train_ids], dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = model(input_ids=inputs, labels=inputs).loss
                if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite training loss')
                loss.backward()
                optimizer.step()
                train_tokens += sum(token not in (bos, boundary) for token in train_ids)
                train_sequence_tokens += len(inputs[0])
                train_prediction_tokens += len(train_ids)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            groups = evaluate(model, validation, name, bos, device)
            report['results'][name] = {'parameters': sum(p.numel() for p in model.parameters()),
                                       'vocabulary': bos, 'mlp_width': inner,
                                       'train_tokens': train_tokens, 'train_sequence_tokens': train_sequence_tokens,
                                       'train_prediction_tokens': train_prediction_tokens,
                                       'train_source_document_bytes_touched': source_bytes_used,
                                       'train_documents_consumed': documents_used,
                                       'optimizer_steps': len(model_train),
                                       'train_seconds': round(elapsed, 3),
                                       'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                                       'groups': groups}
            if diagnostic is not None:
                report['results'][name]['diagnostic_groups'] = evaluate(model, diagnostic, name, bos, device)
            print(name, 'done', flush=True)
            del model, optimizer
            gc.collect()
            if device.type == 'cuda': torch.cuda.empty_cache()
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({'output': str(args.output), 'seed': args.seed,
                      'results': {name: {
                          'train_seconds': value['train_seconds'],
                          'diagnostic_bits_per_byte': {group: metric['bits_per_byte']
                                                       for group, metric in value.get('diagnostic_groups', {}).items()}}
                          for name, value in report['results'].items()}}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
