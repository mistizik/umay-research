#!/usr/bin/env python3
"""Audit the pinned Turkish number-to-words validation Parquet without exporting rows."""
import argparse, hashlib, json
from pathlib import Path
from datetime import date

DATASET = 'GoktugD/turkish-number-words-1m'
REVISION = 'fdec892eebeb53dfed389018f46c0b12b1d270f9'
PARQUET_SHA256 = '1fab5a2ea0f5ad01f09b392611ad6830e7d684fa8fbf7b9f2abd47b88df066bb'
GENERATOR_SHA256 = '38b7e8061db2634a80d7f77ee75d8eeed3bccf7a30e29407dd79fd87f4d5cf6c'
UNITS = ['sıfır', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz']
TENS = ['', 'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan']


def under1000(number):
    out = []
    hundreds, remainder = divmod(number, 100)
    if hundreds:
        if hundreds > 1:
            out.append(UNITS[hundreds])
        out.append('yüz')
    tens, units = divmod(remainder, 10)
    if tens:
        out.append(TENS[tens])
    if units:
        out.append(UNITS[units])
    return ' '.join(out)


def number_to_words(number):
    if type(number) is not int or not 0 <= number <= 999999:
        raise ValueError('number must be an integer from 0 through 999999')
    if number == 0:
        return UNITS[0]
    thousands, remainder = divmod(number, 1000)
    out = []
    if thousands:
        if thousands > 1:
            out.append(under1000(thousands))
        out.append('bin')
    if remainder:
        out.append(under1000(remainder))
    return ' '.join(out)


def main():
    import pyarrow
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = {0: 'sıfır', 1: 'bir', 11: 'on bir', 100: 'yüz', 101: 'yüz bir',
              1000: 'bin', 1001: 'bin bir', 1100: 'bin yüz', 100000: 'yüz bin',
              999999: 'dokuz yüz doksan dokuz bin dokuz yüz doksan dokuz'}
    assert all(number_to_words(n) == expected for n, expected in checks.items())
    digest = hashlib.sha256(args.parquet.read_bytes()).hexdigest()
    if digest != PARQUET_SHA256:
        raise ValueError('Parquet SHA-256 does not match pinned source file')
    table = pq.read_table(args.parquet, columns=['id', 'number', 'words', 'split_name', 'source_type', 'generator_version', 'generator_sha256', 'record_fingerprint'])
    rows = table.to_pylist()
    if len(rows) != 10000:
        raise ValueError(f'expected 10000 validation rows, got {len(rows)}')
    numbers, ids, fingerprints = set(), set(), set()
    mismatches, mismatch_count, provenance_errors, split_errors = [], 0, 0, 0
    fingerprint_hash = hashlib.sha256()
    for row in rows:
        n = row['number']
        numbers.add(n); ids.add(row['id']); fingerprints.add(row['record_fingerprint'])
        fingerprint_hash.update(row['record_fingerprint'].encode('ascii'))
        provenance_errors += row['source_type'] != 'synthetic_rule_based' or row['generator_version'] != '2.0.0' or row['generator_sha256'] != GENERATOR_SHA256
        split_errors += row['split_name'] != 'validation' or n % 100 != 98
        if row['words'] != number_to_words(n):
            mismatch_count += 1
            if len(mismatches) < 20:
                mismatches.append({'number': n, 'record_fingerprint': row['record_fingerprint']})
    if len(numbers) != len(rows) or len(ids) != len(rows) or len(fingerprints) != len(rows):
        raise ValueError('duplicate numbers, IDs, or record fingerprints')
    report = {
        'date': str(date.today()), 'dataset': DATASET, 'hub_revision': REVISION,
        'split': 'validation', 'parquet_file': args.parquet.name, 'parquet_sha256': digest,
        'pyarrow_version': pyarrow.__version__, 'rows': len(rows),
        'unique_numbers': len(numbers), 'number_min': min(numbers), 'number_max': max(numbers),
        'ordered_record_fingerprints_sha256': fingerprint_hash.hexdigest(),
        'provenance_errors': provenance_errors, 'split_errors': split_errors,
        'independent_rule_check': 'Python integer-to-Turkish words implementation for 0..999999; not copied from dataset generator.',
        'exact_matches': len(rows) - mismatch_count, 'mismatch_count': mismatch_count, 'mismatch_examples': mismatches,
        'interpretation': 'All validation targets match the independent conversion rule.' if not mismatches and not provenance_errors and not split_errors else 'Review mismatches, provenance, or split errors.',
        'limitations': 'Narrow synthetic task only; no evidence for general Turkish, chat, currency/decimals, contextual inflection, or model learning. This validation split is used for audit; upstream test split remains untouched.'
    }
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
