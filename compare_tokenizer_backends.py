#!/usr/bin/env python3
"""Compare the pinned 8k HF candidates and seeded SentencePiece on identical text."""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer
from corpus import fingerprint
from verify_corpus import verify

ROOT = Path(__file__).resolve().parent
FIT_REPORT = 'data/tokenizer-repro-20261207/sonuclar.json'
SPM_REPORT = 'reports/sentencepiece-unigram-seeded-repro-20261207.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_backend(tokenizer, rows, sentencepiece=False):
    groups = defaultdict(lambda: {'documents': 0, 'bytes': 0, 'tokens': 0,
                                 'unknown_tokens': 0, 'roundtrip_failures': 0})
    for row in rows:
        text = row['text']
        if sentencepiece:
            ids = tokenizer.encode(text, out_type=int)
            tokens = tokenizer.encode(text, out_type=str)
            unknown = sum(token_id == tokenizer.unk_id() for token_id in ids)
            decoded = tokenizer.decode(ids)
        else:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            ids, tokens = encoded.ids, encoded.tokens
            unknown = sum(token == '[UNK]' and text[start:end] != '[UNK]'
                          for token, (start, end) in zip(tokens, encoded.offsets))
            decoded = tokenizer.decode(ids, skip_special_tokens=False)
        for key in (row['language'], row['language'] + ':' + row['kind']):
            group = groups[key]
            group['documents'] += 1
            group['bytes'] += len(text.encode('utf-8'))
            group['tokens'] += len(ids)
            group['unknown_tokens'] += unknown
            group['roundtrip_failures'] += decoded != text
    return {key: {**value, 'tokens_per_byte': value['tokens'] / value['bytes'] if value['bytes'] else None}
            for key, value in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--tokenizers', type=Path, required=True)
    parser.add_argument('--sentencepiece-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.corpus)
    if not args.output.resolve().is_relative_to((ROOT / 'reports').resolve()):
        raise ValueError('Output must stay under reports/')
    if args.output.exists():
        raise FileExistsError(args.output)

    manifest = json.loads((args.corpus / 'manifest.json').read_text(encoding='utf-8'))
    fit_report_path = ROOT / FIT_REPORT
    fit_report = json.loads(fit_report_path.read_text(encoding='utf-8'))
    fit = fit_report['metadata']
    evaluation_path = args.corpus / 'validation.jsonl'
    if fit['train_sha256'] != manifest['files_sha256']['train.jsonl'] or fit['eval_sha256'] != manifest['files_sha256']['validation.jsonl']:
        raise RuntimeError('HF candidates were not fit and recorded against this corpus revision')
    spm_report_path = ROOT / SPM_REPORT
    spm_report = json.loads(spm_report_path.read_text(encoding='utf-8'))
    if (spm_report['train_jsonl_sha256'] != manifest['files_sha256']['train.jsonl'] or
            spm_report['validation_sha256'] != manifest['files_sha256']['validation.jsonl'] or
            spm_report['models']['first']['model_sha256'] != digest(args.sentencepiece_model) or
            not spm_report['same_piece_ids_and_scores'] or not spm_report['same_canonical_model']):
        raise RuntimeError('SentencePiece artifact does not match its verified repeated-fit report')

    with (args.corpus / 'train.jsonl').open(encoding='utf-8') as source:
        train_hashes = {fingerprint(json.loads(line)['text']) for line in source}
    rows = [json.loads(line) for line in evaluation_path.read_text(encoding='utf-8').splitlines()]
    if train_hashes & {fingerprint(row['text']) for row in rows}:
        raise RuntimeError('Exact train/validation text overlap detected')

    candidate_names = ('bpe', 'wordpiece', 'unigram')
    results = {}
    for name in candidate_names:
        path = args.tokenizers / f'{name}.json'
        if fit_report[name]['tokenizer_sha256'] != digest(path):
            raise RuntimeError(f'{name} candidate does not match its fit report')
        tokenizer = Tokenizer.from_file(str(path))
        results[name] = {'vocab_size': tokenizer.get_vocab_size(with_added_tokens=True),
                         'tokenizer_sha256': digest(path),
                         'groups': evaluate_backend(tokenizer, rows)}
    import sentencepiece as spm
    sentencepiece = spm.SentencePieceProcessor(model_file=str(args.sentencepiece_model))
    results['sentencepiece_unigram'] = {
        'vocab_size': sentencepiece.get_piece_size(),
        'model_sha256': digest(args.sentencepiece_model),
        'canonical_model_sha256': spm_report['models']['first']['canonical_model_sha256_without_input_and_output_prefix'],
        'groups': evaluate_backend(sentencepiece, rows, sentencepiece=True)}
    if {entry['vocab_size'] for entry in results.values()} != {8000}:
        raise RuntimeError('Candidate vocabularies do not all contain 8,000 pieces')

    report = {
        'purpose': 'exploratory compression, unknown-token, and exact roundtrip comparison; not tokenizer selection or model quality',
        'comparison_script_sha256': digest(Path(__file__)),
        'sentencepiece_training_script_sha256': digest(ROOT / 'sentencepiece_unigram_repro.py'),
        'corpus': args.corpus.name,
        'train_sha256': digest(args.corpus / 'train.jsonl'),
        'validation_sha256': digest(evaluation_path),
        'fit_report_sha256': digest(fit_report_path),
        'sentencepiece_repeat_report_sha256': digest(spm_report_path),
        'sentencepiece_version': spm.__version__,
        'tokenizers_version': __import__('tokenizers').__version__,
        'evaluation_documents': len(rows),
        'exact_train_validation_text_overlap': 0,
        'vocab_limit': 8000,
        'preprocessing_note': 'All methods encode the identical original validation strings. HF candidates use ByteLevel; SentencePiece uses identity normalization, byte fallback, no dummy prefix, and CR/LF-to-space only when preparing its training text. This is a practical tokenizer-pipeline comparison, not an algorithm-only ablation.',
        'tokenizers': results,
        'limitations': ['The validation split is small, previously inspected, and synthetic-heavy.',
                        'Different normalization/pre-tokenization pipelines confound algorithm-only conclusions.',
                        'Token count, unknowns, and exact decode are not downstream language-model quality.',
                        'No legal, privacy, or training-data approval is implied.']}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'documents': len(rows), 'vocab_sizes': {k: v['vocab_size'] for k, v in results.items()},
                      'aggregate_validation': {k: results[k]['groups'] for k in results}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
