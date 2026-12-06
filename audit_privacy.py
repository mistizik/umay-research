#!/usr/bin/env python3
"""Count limited pattern matches by source without exporting sampled text."""
import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
from corpus import privacy_flags
from verify_corpus import verify


def audit(rows):
    groups = defaultdict(Counter)
    for row in rows:
        counts = groups[row['language'] + ':' + row['kind']]
        counts['documents'] += 1
        for flag in privacy_flags(row['text']): counts[flag] += 1
    return {key: dict(value) for key, value in groups.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    verify(args.corpus)
    result = {'method': 'rows matching each supported email, Turkish mobile, labelled identity or tax number pattern; not exhaustive', 'splits': {}}
    for split in ('train', 'validation'):
        path = args.corpus / f'{split}.jsonl'
        with path.open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
        with path.open(encoding='utf8') as f: groups = audit(json.loads(line) for line in f)
        result['splits'][split] = {'sha256': digest, 'groups': groups}
    with args.output.open('x', encoding='utf8') as f: json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
