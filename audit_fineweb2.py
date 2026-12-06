#!/usr/bin/env python3
"""Stream-audit complete FineWeb2 quarantine shards without retaining raw text."""
import argparse, hashlib, json, math, re
from collections import Counter
from pathlib import Path

from corpus import privacy_flags

REQUIRED = {'text', 'id', 'url', 'date', 'language_score', 'minhash_cluster_size', 'fasttext_clean_score'}
SCORES = ('language_score', 'fasttext_clean_score')
PINNED_DATASET = 'moganai/turkishfineweb2-cleaned'
PINNED_REVISION = '7c5bd76fa456f1748ceb603d8e57acf24a173339'
PINNED_SHARDS = 203
PINNED_BYTES = 70_466_784_085


def score_bucket(value):
    if value is None or not math.isfinite(float(value)): return 'null_or_nonfinite'
    value = float(value)
    for edge in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0):
        if value < edge: return f'<{edge:g}'
    return '>=1'


def length_bucket(length):
    for edge in (80, 256, 512, 1024, 4096):
        if length < edge: return f'<{edge}'
    return '>=4096'


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quarantine', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.quarantine / 'manifest.json').read_text(encoding='utf-8'))
    files = manifest.get('files')
    if not isinstance(files, list) or not files: raise ValueError('manifest has no files list')
    revision = manifest.get('hub_revision_before', manifest.get('hub_revision', manifest.get('revision')))
    if manifest.get('dataset') != PINNED_DATASET or revision != PINNED_REVISION:
        raise ValueError('manifest does not match the reviewed dataset revision')
    if any(not isinstance(item, dict) or not isinstance(item.get('size_bytes'), int) or item['size_bytes'] <= 0 for item in files):
        raise ValueError('manifest has invalid file sizes')
    names = [item.get('filename') for item in files]
    if any(not isinstance(name, str) or Path(name).name != name for name in names) or len(set(names)) != len(names):
        raise ValueError('manifest filenames are unsafe or duplicated')

    totals, file_results, incomplete = Counter(), [], []
    manifest_errors = []
    conversion_revision = manifest.get('parquet_conversion_revision')
    if not isinstance(conversion_revision, str) or not re.fullmatch(r'[0-9a-f]{40}', conversion_revision):
        manifest_errors.append('manifest_conversion_revision_missing_or_invalid')
    if manifest.get('sha256_source') != 'Hub LFS oid on pinned dataset revision; conversion shard hashes matched':
        manifest_errors.append('manifest_source_hash_provenance_missing')
    if set(names) != {f'{index:04d}.parquet' for index in range(PINNED_SHARDS)}:
        manifest_errors.append('manifest_filename_set_mismatch')
    if len(files) != PINNED_SHARDS: manifest_errors.append('manifest_shard_count_mismatch')
    if sum(item['size_bytes'] for item in files) != PINNED_BYTES: manifest_errors.append('manifest_total_size_mismatch')
    if manifest.get('expected_total_bytes', PINNED_BYTES) != PINNED_BYTES:
        manifest_errors.append('manifest_pinned_total_mismatch')
    if any(not isinstance(item.get('sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', item['sha256']) for item in files):
        manifest_errors.append('manifest_source_sha256_missing_or_invalid')
    score_counts = {name: Counter() for name in SCORES}
    text_lengths, privacy, cluster_sizes = Counter(), Counter(), Counter()
    for item in files:
        name, expected = item['filename'], int(item['size_bytes'])
        path = args.quarantine / name
        if not path.is_file() or path.stat().st_size != expected:
            incomplete.append(name)
            file_results.append({'file': name, 'status': 'missing' if not path.exists() else 'partial',
                                 'expected_bytes': expected, 'observed_bytes': path.stat().st_size if path.exists() else 0})
            continue
        try:
            with path.open('rb') as stream: digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != item['sha256']:
                incomplete.append(name)
                file_results.append({'file': name, 'status': 'source_hash_mismatch', 'bytes': expected,
                                     'sha256': digest})
                continue
            parquet = pq.ParquetFile(path)
            columns = set(parquet.schema_arrow.names)
            if not REQUIRED <= columns: raise ValueError('schema mismatch')
            row_count, local = 0, Counter()
            local_text_lengths, local_privacy, local_clusters = Counter(), Counter(), Counter()
            local_scores = {field: Counter() for field in SCORES}
            for batch in parquet.iter_batches(batch_size=2048, columns=['text', *SCORES, 'minhash_cluster_size']):
                arrays = {field: batch.column(batch.schema.get_field_index(field)).to_pylist() for field in batch.schema.names}
                for text, lang_score, clean_score, cluster in zip(arrays['text'], arrays['language_score'], arrays['fasttext_clean_score'], arrays['minhash_cluster_size']):
                    row_count += 1
                    if not isinstance(text, str):
                        local['non_text_rows'] += 1
                        continue
                    stripped = text.strip()
                    local['empty_text_rows'] += not bool(stripped)
                    local['turkish_character_rows'] += any(c in text for c in 'çğıöşüÇĞİÖŞÜ')
                    local['privacy_scanned_rows'] += 1
                    for flag in privacy_flags(text): local_privacy[flag] += 1
                    local_text_lengths[length_bucket(len(stripped))] += 1
                    for field, value in zip(SCORES, (lang_score, clean_score)):
                        local_scores[field][score_bucket(value)] += 1
                    if cluster is None: local_clusters['null'] += 1
                    elif int(cluster) > 1: local_clusters['cluster_size_gt_1'] += 1
                    else: local_clusters['cluster_size_1'] += 1
            totals['rows'] += row_count
            totals['complete_shards'] += 1
            totals['complete_bytes'] += expected
            totals.update(local)
            text_lengths.update(local_text_lengths)
            privacy.update(local_privacy)
            cluster_sizes.update(local_clusters)
            for field in SCORES: score_counts[field].update(local_scores[field])
            file_results.append({'file': name, 'status': 'complete', 'bytes': expected, 'rows': row_count, 'sha256': digest})
        except Exception:
            incomplete.append(name)
            file_results.append({'file': name, 'status': 'invalid_parquet_or_schema', 'bytes': expected})

    result = {
        'dataset': manifest.get('dataset'), 'revision': revision,
        'status': 'incomplete' if incomplete or manifest_errors else 'integrity_complete',
        'expected_shards': len(files), 'expected_bytes': sum(int(item['size_bytes']) for item in files),
        'manifest_errors': manifest_errors,
        'complete_shards': totals['complete_shards'], 'complete_bytes': totals['complete_bytes'],
        'rows_scanned': totals['rows'], 'counts': dict(totals),
        'text_length_histogram': dict(text_lengths),
        'score_histograms': {key: dict(value) for key, value in score_counts.items()},
        'publisher_duplicate_cluster_histogram': dict(cluster_sizes),
        'limited_privacy_rows_by_pattern': dict(privacy),
        'files': file_results,
        'text_retained': False,
        'training_clearance': 'not_assessed; this structural and heuristic audit is not a privacy, licensing, quality, or benchmark-contamination approval',
        'limitations': 'Privacy checks count rows matching each supported corpus.privacy_flags pattern; they do not count repeated matches within a row or detect all personal data. Score histograms and publisher duplicate-cluster metadata are screening signals, not quality proof. File sizes, Parquet readability, schema, and hashes do not establish upstream rights or benchmark independence.'
    }
    if result['status'] == 'integrity_complete':
        assert result['complete_shards'] == PINNED_SHARDS and result['complete_bytes'] == PINNED_BYTES
    with args.output.open('x', encoding='utf-8') as stream: json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({key: result[key] for key in ('status', 'expected_shards', 'complete_shards', 'rows_scanned', 'training_clearance')}, ensure_ascii=False))
    if incomplete or manifest_errors: raise SystemExit(2)


if __name__ == '__main__': main()
