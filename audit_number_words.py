#!/usr/bin/env python3
"""Audit pinned Turkish number-to-words Parquet splits without exporting row text."""
import argparse, hashlib, json
from pathlib import Path
from datetime import date

DATASET = 'GoktugD/turkish-number-words-1m'
REVISION = 'fdec892eebeb53dfed389018f46c0b12b1d270f9'
PARQUET_SHA256 = '1fab5a2ea0f5ad01f09b392611ad6830e7d684fa8fbf7b9f2abd47b88df066bb'
SOURCE_FILE_SHA256 = {
    'LICENSE': 'f84bd7ff452ae783695d45370c97a130c69a853c19decfb65f15206a8d28d445',
    'PROVENANCE.md': 'f5ef835d1ad3138e43e7587ef0ca380bb852177393f52c020afbb3e9ef7b72d3',
}
TRAIN_SHARDS = {
    'train-00000-of-00010.parquet': 'da3b4c7f8013a4cfd8f1cf4cf847ce35db370293f70570fde32a697f6519e0eb',
    'train-00001-of-00010.parquet': '035008ade3b02281629d6558abf553eabc614fdeb906d9269b9b700cccb32b33',
    'train-00002-of-00010.parquet': 'c8c54755f4115ea69f0ece5111666a1ea51940f84a4fa019495a227635f53130',
    'train-00003-of-00010.parquet': '61e77c5f40fcfc70ab6703336e5ddc3e652a6275aca69fa3ce9f675f22d23022',
    'train-00004-of-00010.parquet': 'd95a0a5ea7a06432c66f9846eced7a56058a9f0bfdef729812dff0ab3dd14846',
    'train-00005-of-00010.parquet': '820d86ec1c462f9354f1381a77b8d3c5926cbab5a501fae8d7aaebb8f8c90ba0',
    'train-00006-of-00010.parquet': '66841ccfd6a168006eb26c265f8bdefe48b0de7013b51df5afe83cbb7e002e97',
    'train-00007-of-00010.parquet': '8909cfe40a9b6f409569d97b9bcaedd74823916955c664e76d9e58c7509f3c69',
    'train-00008-of-00010.parquet': 'dd4732f006b51407f7e747d7c4f630350194ac4392ea91f3085e2849801ef360',
    'train-00009-of-00010.parquet': '3e5d4616edf4c82a28cccbf6af693fd6301add6396f531994fcd2dc2bf51f1b3',
}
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


def matches_split(number, split):
    if split == 'validation':
        return number % 100 == 98
    if split == 'train':
        return number % 100 not in (98, 99)
    raise ValueError('split must be train or validation')


def main():
    import pyarrow
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet', type=Path, nargs='+')
    parser.add_argument('--split', choices=['train', 'validation'], default='validation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.split == 'validation':
        if len(args.parquet) != 1 or args.parquet[0].name != 'validation-00000-of-00001.parquet':
            parser.error('validation requires its single pinned Parquet file')
        expected_hashes = {args.parquet[0].name: PARQUET_SHA256}
        expected_rows = 10000
    else:
        expected_names = sorted(TRAIN_SHARDS)
        if sorted(path.name for path in args.parquet) != expected_names:
            parser.error('train requires all ten pinned train Parquet shards')
        expected_hashes = TRAIN_SHARDS
        expected_rows = 980000
    checks = {0: 'sıfır', 1: 'bir', 11: 'on bir', 100: 'yüz', 101: 'yüz bir',
              1000: 'bin', 1001: 'bin bir', 1100: 'bin yüz', 100000: 'yüz bin',
              999999: 'dokuz yüz doksan dokuz bin dokuz yüz doksan dokuz'}
    assert all(number_to_words(n) == expected for n, expected in checks.items())
    numbers, ids, fingerprints = set(), set(), set()
    mismatches, mismatch_count, provenance_errors, split_errors = [], 0, 0, 0
    fingerprint_hash = hashlib.sha256()
    file_reports, row_count = [], 0
    columns = ['id', 'number', 'words', 'split_name', 'split_group', 'source_type',
               'generator_version', 'generator_sha256', 'record_fingerprint']
    for path in sorted(args.parquet):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_hashes[path.name]:
            raise ValueError(f'{path.name} SHA-256 does not match pinned source file')
        table = pq.read_table(path, columns=columns)
        rows = table.to_pylist()
        file_reports.append({'file': path.name, 'bytes': path.stat().st_size,
                             'sha256': digest, 'rows': len(rows)})
        first_row_index = row_count
        for row_index, row in enumerate(rows):
            n = row['number']
            numbers.add(n); ids.add(row['id']); fingerprints.add(row['record_fingerprint'])
            fingerprint_hash.update(row['record_fingerprint'].encode('ascii'))
            provenance_errors += (row['source_type'] != 'synthetic_rule_based' or
                                  row['generator_version'] != '2.0.0' or
                                  row['generator_sha256'] != GENERATOR_SHA256)
            split_errors += (row['split_name'] != args.split or
                             row['split_group'] != f'mod100:{args.split}' or
                             not matches_split(n, args.split) or
                             row['id'] != f"NUM-{'TR' if args.split == 'train' else 'VA'}-{first_row_index + row_index:07d}")
            if row['words'] != number_to_words(n):
                mismatch_count += 1
                if len(mismatches) < 20:
                    mismatches.append({'number': n, 'record_fingerprint': row['record_fingerprint']})
        row_count += len(rows)
    if row_count != expected_rows:
        raise ValueError(f'expected {expected_rows} {args.split} rows, got {row_count}')
    if len(numbers) != row_count or len(ids) != row_count or len(fingerprints) != row_count:
        raise ValueError('duplicate numbers, IDs, or record fingerprints')
    report = {
        'date': str(date.today()), 'dataset': DATASET, 'hub_revision': REVISION,
        'publisher_license_claim': 'CC0-1.0 in the pinned LICENSE file; inspected separately from the dataset card.',
        'publisher_provenance_claim': 'Synthetic rule-based rows; pinned PROVENANCE says rows are not derived from real-user content or third-party corpora.',
        'reviewed_source_file_sha256': SOURCE_FILE_SHA256,
        'split': args.split, 'files': file_reports,
        'pyarrow_version': pyarrow.__version__, 'rows': row_count,
        'unique_numbers': len(numbers), 'number_min': min(numbers), 'number_max': max(numbers),
        'ordered_record_fingerprints_sha256': fingerprint_hash.hexdigest(),
        'provenance_errors': provenance_errors, 'split_errors': split_errors,
        'independent_rule_check': 'Python integer-to-Turkish words implementation for 0..999999; not copied from dataset generator.',
        'exact_matches': row_count - mismatch_count, 'mismatch_count': mismatch_count, 'mismatch_examples': mismatches,
        'audit_status': 'passed' if not mismatches and not provenance_errors and not split_errors else 'failed',
        'interpretation': f'All {args.split} targets match the independent conversion rule.' if not mismatches and not provenance_errors and not split_errors else 'Review mismatches, provenance, or split errors.',
        'limitations': 'Narrow synthetic task only; no evidence for general Turkish, chat, currency/decimals, contextual inflection, or model learning. The validation split was already audited separately; the upstream test split remains untouched.'
    }
    if args.split == 'validation':
        report['parquet_file'] = file_reports[0]['file']
        report['parquet_sha256'] = file_reports[0]['sha256']
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['audit_status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
