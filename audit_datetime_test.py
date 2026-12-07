#!/usr/bin/env python3
"""Independently check pinned Turkish datetime splits without retaining row text in the report."""
import argparse, collections, hashlib, json, re
from datetime import datetime
from pathlib import Path
from corpus import fingerprint
from verify_corpus import verify

DATASET = 'GoktugD/turkish-datetime-normalization-500k'
REVISION = 'df5d926ba8564bb89549b330c99b2c9ee6ba542f'
PARQUET_SHA256 = '2bab52b739dbd0b87b879dc5ad232021a86a3d18a38cdda49a74b3ca82a9f85b'
TRAIN_SHARDS = {
    'train-00000-of-00005.parquet': '0d842885ca6032a83cf45fae9400a514cbf20dbcab0bb6a887029cf00a81318e',
    'train-00001-of-00005.parquet': '513ef3cd19b69c5064ca9cbe7ec99999eb80d61e166bda3251262354c2c1b266',
    'train-00002-of-00005.parquet': 'c40dfb79e9113eb78ce259b80b39dd060b4f9fc9ecca47d7d6977c044fd01d80',
    'train-00003-of-00005.parquet': 'a8f1d7c581020f54eb0fff44bbdfcf4201e2f2526c6090f42c0e11f6fee24dd2',
    'train-00004-of-00005.parquet': '34f9b456bfd292834303f09d8bad6f36383e1ac85acfcacd33b218e24d1f6a33',
}
SOURCE_FILE_SHA256 = {
    'LICENSE': 'f84bd7ff452ae783695d45370c97a130c69a853c19decfb65f15206a8d28d445',
    'PROVENANCE.md': 'f69f678b0fd33d9d2e6c750d37f4706175f33778fc08cdc3bd0ca7de2b7be5b6',
}
GENERATOR_SHA256 = '38b7e8061db2634a80d7f77ee75d8eeed3bccf7a30e29407dd79fd87f4d5cf6c'
MONTHS = {'ocak': 1, 'şubat': 2, 'mart': 3, 'nisan': 4, 'mayıs': 5, 'haziran': 6,
          'temmuz': 7, 'ağustos': 8, 'eylül': 9, 'ekim': 10, 'kasım': 11, 'aralık': 12}
NUMERIC = re.compile(r'(?P<day>\d{1,2})\.(?P<month>\d{1,2})\.(?P<year>\d{4}) tarihinde (?P<hour>\d{2}):(?P<minute>\d{2})\'da$')
VERBAL = re.compile(r'(?:DTE-(?:TE|TR)-\d+ randevusu )?(?P<day>\d{1,2}) (?P<month>[a-zçğıöşü]+) (?:(?P<year>\d{4}) saat|günü saat) (?P<hour>\d{2}):(?P<minute>\d{2})$')


def parse_input(text):
    marker = 'Zaman kaydı:'
    if text.count(marker) != 1:
        raise ValueError('expected exactly one Zaman kaydı field')
    value = text.split(marker, 1)[1].strip()
    match = NUMERIC.fullmatch(value)
    kind = 'numeric_date'
    if match:
        month = int(match['month'])
        year = int(match['year'])
    else:
        match = VERBAL.fullmatch(value)
        if not match or match['month'] not in MONTHS:
            raise ValueError('unrecognized Turkish date format')
        month = MONTHS[match['month']]
        year = int(match['year']) if match['year'] else None
        kind = 'month_name_with_year' if year is not None else 'month_name_without_year'
    parts = {'year': year, 'month': month, 'day': int(match['day']),
             'hour': int(match['hour']), 'minute': int(match['minute']), 'kind': kind}
    # Validate calendar/time fields without inventing an absent year.
    validation_year = parts['year'] if parts['year'] is not None else 2020
    datetime(validation_year, month, parts['day'], parts['hour'], parts['minute'])
    return parts


def expected_inputs(parquet_paths, split):
    parquet_paths = list(parquet_paths)
    if split == 'test':
        if len(parquet_paths) != 1:
            raise ValueError('test requires its single pinned Parquet file')
        return {parquet_paths[0].name: PARQUET_SHA256}, 5000
    if split == 'train' and sorted(path.name for path in parquet_paths) == sorted(TRAIN_SHARDS):
        return TRAIN_SHARDS, 490000
    if split == 'train':
        raise ValueError('train requires all five pinned train Parquet shards')
    raise ValueError('split must be train or test')


def audit(parquet_paths, compare_corpora=(), split='test'):
    import pyarrow.parquet as pq

    parquet_paths = [parquet_paths] if isinstance(parquet_paths, Path) else list(parquet_paths)
    expected_hashes, expected_rows = expected_inputs(parquet_paths, split)
    file_reports = []
    ids, fingerprints, text_fingerprints = set(), set(), set()
    kinds, templates, target_years, timezones, split_groups = (collections.Counter() for _ in range(5))
    full_target_checkable = missing_year = 0
    year_errors = month_errors = day_errors = time_errors = timezone_errors = 0
    split_errors = provenance_errors = row_count = 0
    ordered_fingerprints = hashlib.sha256()
    for parquet_path in sorted(parquet_paths):
        actual_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
        if actual_hash != expected_hashes[parquet_path.name]:
            raise ValueError(f'{parquet_path.name} SHA-256 does not match pinned source file')
        shard_rows = pq.read_table(parquet_path).to_pylist()
        file_reports.append({'file': parquet_path.name, 'bytes': parquet_path.stat().st_size,
                             'sha256': actual_hash, 'rows': len(shard_rows)})
        row_count += len(shard_rows)
        for row in shard_rows:
            ids.add(row['id'])
            fingerprints.add(row['record_fingerprint'])
            text_fingerprints.add(fingerprint(row['text']))
            ordered_fingerprints.update(row['record_fingerprint'].encode('ascii'))
            templates[row['template_id']] += 1
            split_errors += (row['split_name'] != split or row['split_group'] != f'mod100:{split}')
            provenance_errors += (row['source_type'] != 'synthetic_rule_based' or
                                  row['generator_version'] != '2.0.0' or
                                  row['generator_sha256'] != GENERATOR_SHA256 or
                                  row['provenance'] != 'synthetic://GoktugD/turkish-nlp-suite/v2')
            split_groups[row['split_group']] += 1
            parts = parse_input(row['text'])
            kinds[parts['kind']] += 1
            target = datetime.fromisoformat(row['normalized_datetime'])
            target_years[target.year] += 1
            timezones[row['timezone']] += 1
            month_errors += target.month != parts['month']
            day_errors += target.day != parts['day']
            time_errors += (target.hour, target.minute) != (parts['hour'], parts['minute'])
            timezone_errors += row['timezone'] != 'Europe/Istanbul' or target.utcoffset().total_seconds() != 3 * 3600
            if parts['year'] is None:
                missing_year += 1
            else:
                full_target_checkable += 1
                year_errors += target.year != parts['year']
        del shard_rows
    count = row_count
    if count != expected_rows:
        raise ValueError(f'{split} expected {expected_rows} rows, found {count}')
    if not count or len(ids) != count or len(fingerprints) != count:
        raise ValueError('empty split or duplicate IDs/fingerprints')
    if len(text_fingerprints) != count:
        raise ValueError(f'duplicate normalized {split} input text')
    corpus_overlaps = {}
    for corpus_path in compare_corpora:
        verified = verify(corpus_path)
        counts = {}
        for corpus_split in ('train', 'validation', 'test'):
            with (corpus_path / f'{corpus_split}.jsonl').open(encoding='utf-8') as f:
                source_fingerprints = {fingerprint(json.loads(line)['text']) for line in f}
                counts[corpus_split] = len(text_fingerprints & source_fingerprints)
        manifest_sha256 = hashlib.sha256((corpus_path / 'manifest.json').read_bytes()).hexdigest()
        corpus_overlaps[corpus_path.name] = {'manifest_sha256': manifest_sha256,
                                             'verified_documents': {s: verified[s]['documents'] for s in verified},
                                             'exact_normalized_text_overlaps': counts}
    return {
        'purpose': f'independent deterministic-label audit of pinned {split} split; not a model score',
        'dataset': DATASET, 'revision': REVISION, 'split': split,
        'parquet_file': file_reports[0]['file'] if split == 'test' else None,
        'parquet_sha256': file_reports[0]['sha256'] if split == 'test' else None,
        'parquet_files': file_reports,
        'pinned_source_file_sha256': SOURCE_FILE_SHA256,
        'rows': count,
        'unique_ids': len(ids), 'unique_record_fingerprints': len(fingerprints),
        'unique_normalized_input_texts': len(text_fingerprints),
        'ordered_record_fingerprints_sha256': ordered_fingerprints.hexdigest(),
        'exact_overlap_with_model_corpora': corpus_overlaps,
        'template_counts': dict(sorted(templates.items())), 'input_date_format_counts': dict(sorted(kinds.items())),
        'target_year_counts': dict(sorted(target_years.items())), 'timezone_counts': dict(sorted(timezones.items())),
        'fully_specified_targets': full_target_checkable,
        'year_missing_from_input': missing_year,
        'target_match_errors': {'year_when_present': year_errors, 'month': month_errors,
                                'day': day_errors, 'hour_minute': time_errors,
                                'timezone_or_offset': timezone_errors},
        'split_group_counts': dict(sorted(split_groups.items())),
        'split_errors': split_errors, 'provenance_errors': provenance_errors,
        'interpretation': ('The explicit date/time fields were independently checked. Rows without an input year '
                           'have an underdetermined year and must not be counted as fully answerable unless a '
                           'year-default rule is made explicit in the prompt/task spec.'),
        'limitations': ('Synthetic templates only; no human linguistic review, ambiguous real-world dates, OCR, '
                        'relative expressions, DST edge cases, or model performance were evaluated. Input text is '
                        'not written to the report.')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parquet', type=Path, nargs='+')
    p.add_argument('--split', choices=['train', 'test'], default='test')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compare-corpus', type=Path, action='append', default=[],
                   help='Verified corpus directory to check for exact normalized text overlap')
    args = p.parse_args()
    report = audit(args.parquet, args.compare_corpus, args.split)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
