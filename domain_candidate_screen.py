#!/usr/bin/env python3
"""Screen Turkish finance/document dataset candidates without retaining sampled rows."""
import argparse, hashlib, json, math, urllib.parse, urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from corpus import fetch, privacy_flags

ROOT = Path(__file__).resolve().parent
WINDOWS, ROWS_PER_WINDOW = 6, 10
CANDIDATES = [
    ('moganai/turkish-synthetic-documents', 'd1841c6012f63654f783f7f35ec7e5ee71ce57b8',
     [('default', 'train')], 'synthetic Turkish document and extraction examples'),
    ('yhcelebi/enterprise-data', '422651eb69dc134675e825528c52db60a9e838e2',
     [(name, 'train') for name in ('invoices', 'invoice_lines', 'invoice_payments', 'gl_journal_lines', 'chart_of_accounts')],
     'synthetic accounting tables and reconciliation relations'),
    ('keaxe21/fiscus-financial-workflow-state-fixtures', '86178237e0c5d75f4ff08b6452cbd9b2d25cb061',
     [('default', 'test')], 'synthetic workflow-state fixtures; test-only candidate'),
    ('AlicanKiraz0/Turkish-Finance-SFT-Dataset', 'd106acf808bfa59040b1290d360314d079ef1cb7',
     [('default', 'train')], 'Turkish finance question-answer SFT'),
    ('Dbmaxwell/turkish-finance-instruction-dataset', 'c5f4d777daf5b1b3c869084f3921724665c2b4ce',
     [('default', 'train')], 'mixed-source finance instruction data'),
]
MEDIA_KEYS = {'image', 'audio', 'video', 'bytes', 'path'}
TEXT_KEYS = {'text', 'tur', 'content', 'document', 'description', 'question', 'answer',
             'prompt', 'response', 'messages', 'qa', 'fields', 'invoice', 'completion',
             'rationale_tr', 'event', 'external_result', 'approval_state', 'expected_status',
             'financial_effect', 'retry_policy', 'reason_code'}


def offsets(total, windows=WINDOWS, width=ROWS_PER_WINDOW):
    if total <= 0:
        return []
    if total <= windows * width:
        return list(range(0, total, width))
    count = min(windows, max(1, math.ceil(total / width)))
    if count == 1:
        return [0]
    return [i * max(0, total - width) // (count - 1) for i in range(count)]


def flatten_strings(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() not in MEDIA_KEYS:
                yield from flatten_strings(item, path + (str(key),))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_strings(item, path)
    elif isinstance(value, str) and value:
        yield path, value


def summarize_rows(rows, features):
    hashes, texts, privacy = set(), [], Counter()
    fields, type_values = Counter(), Counter()
    turkish_rows = 0
    for row in rows:
        hashes.add(hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest())
        strings = list(flatten_strings(row))
        all_text = '\n'.join(value for _, value in strings)
        for flag in privacy_flags(all_text):
            privacy[flag] += 1
        row_text, row_fields = [], set()
        for path, value in strings:
            if path and (path[-1].lower() in TEXT_KEYS or len(value) >= 120):
                row_text.append(value)
                row_fields.add('.'.join(path))
                if path[-1].lower() in {'tur', 'type', 'doc_type', 'document_type', 'category'}:
                    type_values[value[:80]] += 1
        fields.update(row_fields)
        joined = '\n'.join(row_text)
        if joined:
            texts.append(len(joined.encode('utf-8')))
            if any(char in joined for char in 'çğıöşüÇĞİÖŞÜ'):
                turkish_rows += 1
    sizes = sorted(texts)
    def percentile(p):
        return sizes[min(len(sizes)-1, int((len(sizes)-1)*p))] if sizes else None
    return {
        'rows_received': len(rows), 'unique_sampled_rows': len(hashes),
        'duplicate_sampled_rows': len(rows)-len(hashes),
        'features': [{'name': f.get('name'), 'type': f.get('type')} for f in features],
        'nonempty_text_field_rows': dict(fields.most_common(25)),
        'rows_with_turkish_specific_characters_in_text_fields': turkish_rows,
        'text_field_utf8_bytes': {'min': sizes[0] if sizes else None, 'median': percentile(.5), 'p95': percentile(.95), 'max': sizes[-1] if sizes else None},
        'sampled_category_counts': dict(type_values.most_common(20)),
        'limited_privacy_pattern_rows_by_type': dict(privacy),
    }


def failed_sample_status(splits):
    return 'partial_sample_failure' if any(s.get('summary', {}).get('rows_received', 0) for s in splits) else 'viewer_unavailable'


def api_url(path, **params):
    return 'https://datasets-server.huggingface.co/' + path + '?' + urllib.parse.urlencode(params)


def viewer_json(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'MistizikResearch/0.4'})
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read(4_000_001)
    if len(body) > 4_000_000:
        raise ValueError('Dataset Viewer response exceeded 4 MB safety cap')
    return json.loads(body)


def audit_candidate(dataset, expected_revision, selections, purpose):
    item = fetch('https://huggingface.co/api/datasets/' + dataset)
    revision = item.get('sha', '')
    card_data = item.get('cardData') or {}
    result = {'dataset': dataset, 'url': f'https://huggingface.co/datasets/{dataset}',
              'purpose': purpose, 'expected_revision': expected_revision,
              'observed_revision_before': revision,
              'publisher_license_metadata': card_data.get('license'),
              'revision_matches_inventory_snapshot': revision == expected_revision,
              'splits': [], 'viewer_revision_note': 'Dataset Viewer rows API does not expose a revision parameter; Hub revision is checked before and after sampling.'}
    if revision != expected_revision:
        result['status'] = 'revision_mismatch; skipped row sampling'
        return result
    try:
        split_info = viewer_json(api_url('splits', dataset=dataset))
    except Exception as exc:
        result.update({'status': 'viewer_unavailable', 'viewer_error': type(exc).__name__})
        return result
    available = {(entry['config'], entry['split']) for entry in split_info.get('splits', [])}
    for config, split in selections:
        sample = {'config': config, 'split': split}
        if (config, split) not in available:
            sample['error'] = 'requested split is unavailable'
            result['splits'].append(sample)
            continue
        offsets_seen, rows_seen, features, total = [], [], [], None
        errors = []
        try:
            first = viewer_json(api_url('rows', dataset=dataset, config=config, split=split, offset=0, length=1))
        except Exception as exc:
            sample['error'] = type(exc).__name__
            if getattr(exc, 'code', None) is not None:
                sample['error_code'] = exc.code
            result['splits'].append(sample)
            result['status'] = failed_sample_status(result['splits'])
            return result
        total, features = first.get('num_rows_total'), first.get('features', [])
        for offset in offsets(total):
            try:
                page = viewer_json(api_url('rows', dataset=dataset, config=config, split=split,
                                           offset=offset, length=min(ROWS_PER_WINDOW, max(1, total-offset))))
                rows_seen.extend(entry['row'] for entry in page.get('rows', []))
                offsets_seen.append(offset)
            except Exception as exc:
                error = {'offset': offset, 'error': type(exc).__name__}
                if getattr(exc, 'code', None) is not None:
                    error['error_code'] = exc.code
                errors.append(error)
                if getattr(exc, 'code', None) == 429:
                    break
        sample.update({'reported_rows': total, 'windows_received': len(offsets_seen),
                       'sample_offsets': offsets_seen, 'request_errors': errors,
                       'summary': summarize_rows(rows_seen, features)})
        result['splits'].append(sample)
        if errors and len(offsets_seen) == 0:
            result['status'] = failed_sample_status(result['splits'])
            return result
        if errors:
            result['status'] = 'partial_sample_failure'
            return result
    result['observed_revision_after'] = fetch('https://huggingface.co/api/datasets/' + dataset).get('sha', '')
    result['status'] = 'sampled' if result['observed_revision_after'] == expected_revision else 'revision_changed_during_sampling'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'reports').resolve()):
        raise ValueError('Output must stay under reports/')
    if args.output.exists():
        raise FileExistsError(args.output)
    candidates, stopped_reason = [], None
    for candidate in CANDIDATES:
        result = audit_candidate(*candidate)
        candidates.append(result)
        if result['status'] in {'viewer_unavailable', 'partial_sample_failure'}:
            stopped_reason = 'Stopped after Dataset Viewer failure to avoid repeated requests.'
            break
    report = {'date': datetime.now(timezone.utc).date().isoformat(),
              'method': f'{WINDOWS} evenly spaced windows of up to {ROWS_PER_WINDOW} rows per selected split; sample text is processed in memory and never written to report or printed.',
              'candidates': candidates,
              'stopped_reason': stopped_reason,
              'limitations': ['Dataset-card license metadata and upstream claims are not independently adjudicated.',
                              'Viewer endpoint is not revision-pinned; the Hub revision is checked before and after but cached rows may not exactly match it.',
                              'Small row samples and regex patterns cannot establish privacy, correctness, diversity, rights, or training suitability.',
                              'Synthetic/example data may be more useful as a held-out harness fixture than as training data.']}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'candidate_count': len(candidates),
                      'statuses': Counter(row['status'] for row in candidates)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
