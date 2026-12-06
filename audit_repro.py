#!/usr/bin/env python3
"""Compare two trained tokenizer files on validation without exporting text."""
import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import tokenizers
from tokenizers import Tokenizer
from verify_corpus import verify


def compare(first, second, rows):
    a, b = first.get_vocab(), second.get_vocab()
    shared = a.keys() & b.keys()
    groups = defaultdict(Counter)
    for row in rows:
        text = row['text']
        x = first.encode(text, add_special_tokens=False)
        y = second.encode(text, add_special_tokens=False)
        group = groups[row['language'] + ':' + row['kind']]
        group['documents'] += 1
        group['different_token_ids'] += x.ids != y.ids
        group['different_token_strings'] += x.tokens != y.tokens
        group['different_token_counts'] += len(x.ids) != len(y.ids)
        group['different_decoded_text'] += first.decode(x.ids, skip_special_tokens=False) != second.decode(y.ids, skip_special_tokens=False)
    return {'vocab': {'first': len(a), 'second': len(b), 'only_first': len(a.keys()-b.keys()),
                      'only_second': len(b.keys()-a.keys()),
                      'shared_with_different_ids': sum(a[token] != b[token] for token in shared)},
            'groups': {key: dict(value) for key, value in groups.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--first', type=Path, required=True)
    p.add_argument('--second', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    verify(args.corpus)
    validation = args.corpus / 'validation.jsonl'
    with validation.open(encoding='utf8') as f: rows = [json.loads(line) for line in f]
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    result = {'metadata': {'split': 'validation', 'validation_sha256': digest(validation),
                           'first_sha256': digest(args.first), 'second_sha256': digest(args.second),
                           'tokenizers_version': tokenizers.__version__},
              **compare(Tokenizer.from_file(str(args.first)), Tokenizer.from_file(str(args.second)), rows)}
    with args.output.open('x', encoding='utf8') as f: json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
