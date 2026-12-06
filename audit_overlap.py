#!/usr/bin/env python3
"""Count high-overlap validation documents without releasing their text."""
import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
from corpus import word_shingles
from verify_corpus import verify


def audit(train, validation):
    index, previous = defaultdict(list), []
    for row in train:
        shingles = word_shingles(row['text'])
        if len(shingles) < 10: continue
        for shingle in shingles: index[shingle].append(len(previous))
        previous.append(shingles)
    groups = defaultdict(Counter)
    for row in validation:
        shingles = word_shingles(row['text'])
        group = groups[row['language'] + ':' + row['kind']]
        group['documents'] += 1
        if len(shingles) < 10:
            group['too_short'] += 1
            continue
        candidates = {i for shingle in shingles for i in index.get(shingle, ())}
        score = max((len(shingles & previous[i]) / len(shingles | previous[i]) for i in candidates), default=0)
        for threshold in (.6, .7, .8, .9):
            if score >= threshold: group[f'at_least_{threshold}'] += 1
    return {group: dict(counts) for group, counts in groups.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    verify(args.corpus)
    paths = {name: args.corpus / f'{name}.jsonl' for name in ('train', 'validation')}
    rows = {name: [json.loads(line) for line in path.open(encoding='utf8')] for name, path in paths.items()}
    result = {'method': '5-word shingle set Jaccard; minimum 10 unique shingles; train vs validation only',
              'sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
              'groups': audit(rows['train'], rows['validation'])}
    with args.output.open('x', encoding='utf8') as f: json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
