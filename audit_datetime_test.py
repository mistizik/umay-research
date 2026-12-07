#!/usr/bin/env python3
"""Independently check a pinned Turkish datetime test split without retaining row text in the report."""
import argparse, collections, hashlib, json, re
from datetime import datetime
from pathlib import Path
from corpus import fingerprint
from verify_corpus import verify

DATASET = 'GoktugD/turkish-datetime-normalization-500k'
REVISION = 'df5d926ba8564bb89549b330c99b2c9ee6ba542f'
PARQUET_SHA256 = '2bab52b739dbd0b87b879dc5ad232021a86a3d18a38cdda49a74b3ca82a9f85b'
GENERATOR_SHA256 = '38b7e8061db2634a80d7f77ee75d8eeed3bccf7a30e29407dd79fd87f4d5cf6c'
MONTHS = {'ocak': 1, 'şubat': 2, 'mart': 3, 'nisan': 4, 'mayıs': 5, 'haziran': 6,
          'temmuz': 7, 'ağustos': 8, 'eylül': 9, 'ekim': 10, 'kasım': 11, 'aralık': 12}
NUMERIC = re.compile(r'(?P<day>\d{1,2})\.(?P<month>\d{1,2})\.(?P<year>\d{4}) tarihinde (?P<hour>\d{2}):(?P<minute>\d{2})\'da$')
VERBAL = re.compile(r'(?:DTE-TE-\d+ randevusu )?(?P<day>\d{1,2}) (?P<month>[a-zçğıöşü]+) (?:(?P<year>\d{4}) saat|günü saat) (?P<hour>\d{2}):(?P<minute>\d{2})$')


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


def audit(parquet_path, compare_corpora=()):
    import pyarrow.parquet as pq

    actual_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    if actual_hash != PARQUET_SHA256:
        raise ValueError('Parquet SHA-256 does not match pinned test file')
    rows = pq.read_table(parquet_path).to_pylist()
    ids, fingerprints = set(), set()
    kinds, templates, target_years, timezones = (collections.Counter() for _ in range(4))
    full_target_checkable = 0
    missing_year = 0
    year_errors = month_errors = day_errors = time_errors = timezone_errors = 0
    split_errors = provenance_errors = 0
    ordered_fingerprints = hashlib.sha256()
    for row in rows:
        ids.add(row['id'])
        fingerprints.add(row['record_fingerprint'])
        ordered_fingerprints.update(row['record_fingerprint'].encode('ascii'))
        templates[row['template_id']] += 1
        split_errors += row['split_name'] != 'test'
        provenance_errors += (row['source_type'] != 'synthetic_rule_based' or
                              row['generator_version'] != '2.0.0' or
                              row['generator_sha256'] != GENERATOR_SHA256)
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
    count = len(rows)
    if not count or len(ids) != count or len(fingerprints) != count:
        raise ValueError('empty split or duplicate IDs/fingerprints')
    test_fingerprints = {fingerprint(row['text']) for row in rows}
    if len(test_fingerprints) != count:
        raise ValueError('duplicate normalized test input text')
    corpus_overlaps = {}
    for corpus_path in compare_corpora:
        verified = verify(corpus_path)
        counts = {}
        for split in ('train', 'validation', 'test'):
            with (corpus_path / f'{split}.jsonl').open(encoding='utf-8') as f:
                source_fingerprints = {fingerprint(json.loads(line)['text']) for line in f}
            counts[split] = len(test_fingerprints & source_fingerprints)
        manifest_sha256 = hashlib.sha256((corpus_path / 'manifest.json').read_bytes()).hexdigest()
        corpus_overlaps[corpus_path.name] = {'manifest_sha256': manifest_sha256,
                                             'verified_documents': {s: verified[s]['documents'] for s in verified},
                                             'exact_normalized_text_overlaps': counts}
    return {
        'purpose': 'independent deterministic-label audit of pinned test split; not a model score',
        'dataset': DATASET, 'revision': REVISION, 'split': 'test',
        'parquet_file': parquet_path.name, 'parquet_sha256': actual_hash, 'rows': count,
        'unique_ids': len(ids), 'unique_record_fingerprints': len(fingerprints),
        'unique_normalized_input_texts': len(test_fingerprints),
        'ordered_record_fingerprints_sha256': ordered_fingerprints.hexdigest(),
        'exact_overlap_with_model_corpora': corpus_overlaps,
        'template_counts': dict(sorted(templates.items())), 'input_date_format_counts': dict(sorted(kinds.items())),
        'target_year_counts': dict(sorted(target_years.items())), 'timezone_counts': dict(sorted(timezones.items())),
        'fully_specified_targets': full_target_checkable,
        'year_missing_from_input': missing_year,
        'target_match_errors': {'year_when_present': year_errors, 'month': month_errors,
                                'day': day_errors, 'hour_minute': time_errors,
                                'timezone_or_offset': timezone_errors},
        'split_errors': split_errors, 'provenance_errors': provenance_errors,
        'interpretation': ('The explicit date/time fields were independently checked. Rows without an input year '
                           'have an underdetermined year and must not be counted as fully answerable unless a '
                           'year-default rule is made explicit in the prompt/task spec.'),
        'limitations': ('Synthetic templates only; no human linguistic review, ambiguous real-world dates, OCR, '
                        'relative expressions, DST edge cases, or model performance were evaluated. Input text is '
                        'not written to the report.')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parquet', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compare-corpus', type=Path, action='append', default=[],
                   help='Verified corpus directory to check for exact normalized text overlap')
    args = p.parse_args()
    report = audit(args.parquet, args.compare_corpus)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
