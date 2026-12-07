#!/usr/bin/env python3
"""Compare fresh Unigram artifacts without retaining validation text."""
import argparse, hashlib, json, platform
from collections import Counter, defaultdict
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer
from verify_corpus import verify


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_vocab(model_json, digits):
    vocab = model_json['model']['vocab']
    unknown = [piece for piece in vocab if piece[0] == '[UNK]']
    pieces = [[token, round(float(score), digits)] for token, score in vocab if token != '[UNK]']
    pieces.sort(key=lambda piece: piece[0])
    return unknown + pieces


def compare(first, second, rows):
    vocab_a, vocab_b = first.get_vocab(), second.get_vocab()
    shared = vocab_a.keys() & vocab_b.keys()
    groups = defaultdict(Counter)
    for row in rows:
        text = row['text']
        a = first.encode(text, add_special_tokens=False)
        b = second.encode(text, add_special_tokens=False)
        group = groups[row['language'] + ':' + row['kind']]
        group['documents'] += 1
        group['different_token_ids'] += a.ids != b.ids
        group['different_token_strings'] += a.tokens != b.tokens
        group['different_token_counts'] += len(a.ids) != len(b.ids)
        group['different_decoded_text'] += first.decode(a.ids, skip_special_tokens=False) != second.decode(b.ids, skip_special_tokens=False)
    return {
        'vocabulary': {
            'first_size': len(vocab_a), 'second_size': len(vocab_b),
            'tokens_only_in_first': len(vocab_a.keys() - vocab_b.keys()),
            'tokens_only_in_second': len(vocab_b.keys() - vocab_a.keys()),
            'shared_tokens_with_different_ids': sum(vocab_a[token] != vocab_b[token] for token in shared),
        },
        'validation': {key: dict(value) for key, value in groups.items()},
    }


def rounding_diagnostic(first_json, second_json, first_tokenizer, rows, digits=(4, 3, 2, 1)):
    result = {}
    for precision in digits:
        normalized_a = json.loads(json.dumps(first_json))
        normalized_b = json.loads(json.dumps(second_json))
        normalized_a['model']['vocab'] = canonical_vocab(normalized_a, precision)
        normalized_b['model']['vocab'] = canonical_vocab(normalized_b, precision)
        candidate = Tokenizer.from_str(json.dumps(normalized_a, ensure_ascii=False))
        changed_segments = changed_counts = 0
        for row in rows:
            original = first_tokenizer.encode(row['text'], add_special_tokens=False)
            rounded = candidate.encode(row['text'], add_special_tokens=False)
            changed_segments += original.tokens != rounded.tokens
            changed_counts += len(original.ids) != len(rounded.ids)
        result[str(precision)] = {
            'canonical_vocab_matches_across_artifacts': normalized_a['model']['vocab'] == normalized_b['model']['vocab'],
            'validation_documents_with_segmentation_change_vs_first': changed_segments,
            'validation_documents_with_token_count_change_vs_first': changed_counts,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-environment', default='not recorded')
    args = parser.parse_args()
    verify(args.corpus)
    validation = args.corpus / 'validation.jsonl'
    rows = [json.loads(line) for line in validation.read_text(encoding='utf-8').splitlines()]
    first_json, second_json = json.loads(args.first.read_text(encoding='utf-8')), json.loads(args.second.read_text(encoding='utf-8'))
    first_vocab = first_json['model']['vocab']
    second_vocab = second_json['model']['vocab']
    pieces_a, pieces_b = {token: float(score) for token, score in first_vocab}, {token: float(score) for token, score in second_vocab}
    if pieces_a.keys() != pieces_b.keys():
        score_deltas = []
    else:
        score_deltas = [abs(pieces_a[token] - pieces_b[token]) for token in pieces_a]
    first, second = Tokenizer.from_file(str(args.first)), Tokenizer.from_file(str(args.second))
    training = compare(first, second, rows)
    report = {
        'purpose': 'fresh Unigram repeated-process reproducibility and score-rounding diagnostic; no raw text retained',
        'script_sha256': digest(Path(__file__)),
        'corpus': args.corpus.name,
        'train_sha256': digest(args.corpus / 'train.jsonl'),
        'validation_sha256': digest(validation),
        'python_version': platform.python_version(),
        'tokenizers_version': tokenizers.__version__,
        'training_script_sha256': digest(Path('train_unigram_repro.py')),
        'training_environment': args.training_environment,
        'artifacts': {'first_sha256': digest(args.first), 'second_sha256': digest(args.second)},
        **training,
        'score_comparison': {
            'same_token_set': pieces_a.keys() == pieces_b.keys(),
            'tokens_with_different_scores': sum(pieces_a[token] != pieces_b[token] for token in pieces_a.keys() & pieces_b.keys()),
            'scores_differing_by_more_than_1e-8': sum(delta > 1e-8 for delta in score_deltas),
            'max_absolute_score_delta': max(score_deltas, default=None),
        },
        'score_rounding_diagnostic': rounding_diagnostic(first_json, second_json, first, rows),
        'limitations': [
            'Only the supplied corpus, validation split, artifacts, and tokenizers version were checked.',
            'Validation was previously used and is a reproducibility diagnostic, not independent quality evidence.',
            'A rounded-score match does not prove equivalence on unseen text; score rounding can change tokenization.',
            'Do not regenerate a tokenizer after model embeddings or adapters depend on its token IDs.',
        ],
    }
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'artifacts': report['artifacts'],
                      'score_comparison': report['score_comparison'],
                      'rounding': report['score_rounding_diagnostic']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
