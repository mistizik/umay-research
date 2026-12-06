#!/usr/bin/env python3
"""Summarize a pinned, quarantined Parquet sample without exporting its text."""
import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
from corpus import clean, fingerprint, near_shingle_match, privacy_flag, word_shingles
from verify_corpus import verify


def analyze(texts, reference):
    index, previous, exact = defaultdict(list), [], set()
    for row in reference:
        exact.add(fingerprint(row['text']))
        shingles = word_shingles(row['text'])
        if len(shingles) < 10: continue
        for shingle in shingles: index[shingle].append(len(previous))
        previous.append(shingles)
    counts = Counter()
    seen = set()
    for text in texts:
        counts['sampled_rows'] += 1
        if not isinstance(text, str):
            counts['non_text'] += 1
            continue
        counts['under_80_characters'] += len(text.strip()) < 80
        counts['turkish_specific_character'] += any(c in text for c in 'çğıöşüÇĞİÖŞÜ')
        flag = privacy_flag(text)
        if flag: counts['privacy_' + flag] += 1
        key = fingerprint(text)
        if key in seen: counts['sample_exact_duplicate'] += 1
        seen.add(key)
        window = clean(text)
        if not window:
            counts['no_comparable_window'] += 1
            continue
        if fingerprint(window) in exact: counts['reference_exact'] += 1
        shingles = word_shingles(window)
        if len(shingles) < 10: counts['too_few_shingles'] += 1
        elif near_shingle_match(shingles, index, previous): counts['reference_near_07'] += 1
    return dict(counts)


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('quarantine', type=Path)
    p.add_argument('corpus', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.quarantine/'manifest.json').read_text())
    if manifest.get('status') != 'quarantined_unreviewed': raise ValueError('not a quarantined source')
    with (args.quarantine/'data.parquet').open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != manifest['sha256']: raise ValueError('source hash mismatch')
    verify(args.corpus)
    paths = [args.corpus/f'{s}.jsonl' for s in ('train', 'validation')]
    reference = [json.loads(line) for path in paths for line in path.open(encoding='utf-8')]
    parquet = pq.ParquetFile(args.quarantine/'data.parquet')
    stride = max(1, parquet.metadata.num_rows // 2000)
    texts, offset = [], 0
    for batch in parquet.iter_batches(batch_size=4096, columns=['text']):
        column = batch.column(0)
        texts.extend(column[i-offset].as_py() for i in range(((offset+stride-1)//stride)*stride, offset+len(column), stride))
        offset += len(column)
    result = {'dataset': manifest['dataset'], 'revision': manifest['revision'], 'parquet_sha256': digest,
              'source_rows': parquet.metadata.num_rows, 'sample_stride': stride,
              'reference_sha256': {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'counts': analyze(texts, reference),
              'limitations': 'Systematic sample, not representative; language, source rights, privacy and benchmark contamination not established. Near overlap checks only 512-character windows against train/validation and misses short or paraphrased text.'}
    with args.output.open('x', encoding='utf-8') as f: json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
