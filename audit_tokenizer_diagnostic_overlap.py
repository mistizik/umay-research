#!/usr/bin/env python3
"""Check a pinned tokenizer diagnostic for exact normalized overlap without reporting its text."""
import argparse, hashlib, json
from pathlib import Path

from corpus import fingerprint
from verify_corpus import verify


def exact_overlap_counts(diagnostic_rows, corpus_splits):
    diagnostic = {fingerprint(row['text']) for row in diagnostic_rows}
    return {name: {split: len(diagnostic & {fingerprint(row['text']) for row in rows})
                   for split, rows in splits.items()}
            for name, splits in corpus_splits.items()}


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_probe(probe_path, corpus_manifest):
    manifest = json.loads((probe_path / 'manifest.json').read_text(encoding='utf8'))
    probe_file = probe_path / 'probe.jsonl'
    digest = file_sha256(probe_file)
    if manifest.get('status') != 'complete' or digest != manifest.get('probe_sha256'):
        raise ValueError('Incomplete or altered diagnostic probe')
    for split in ('train', 'validation'):
        if manifest.get(split + '_sha256') != corpus_manifest['files_sha256'][split + '.jsonl']:
            raise ValueError('Diagnostic was checked against a different model corpus')
    rows = [json.loads(line) for line in probe_file.open(encoding='utf8')]
    if len(rows) != manifest.get('selected') or len({row.get('id') for row in rows}) != len(rows):
        raise ValueError('Diagnostic row count or IDs invalid')
    return rows, digest


def audit(probe_path, model_corpus, fit_corpus):
    model = verify(model_corpus)
    fit = verify(fit_corpus)
    model_manifest = json.loads((model_corpus / 'manifest.json').read_text(encoding='utf8'))
    fit_manifest = json.loads((fit_corpus / 'manifest.json').read_text(encoding='utf8'))
    rows, probe_sha256 = load_probe(probe_path, model_manifest)
    corpora = {}
    for name, root in (('model_corpus', model_corpus), ('tokenizer_fit_corpus', fit_corpus)):
        corpora[name] = {
            split: [json.loads(line) for line in (root / f'{split}.jsonl').open(encoding='utf8')]
            for split in ('train', 'validation', 'test')}
    overlaps = exact_overlap_counts(rows, corpora)
    return {
        'purpose': 'exact normalized-text overlap check for a tokenizer diagnostic; not semantic deduplication',
        'diagnostic_documents': len(rows),
        'diagnostic_probe_sha256': probe_sha256,
        'diagnostic_manifest_sha256': file_sha256(probe_path / 'manifest.json'),
        'compared_corpora': {
            'model_corpus': {'path': model_corpus.name,
                             'manifest_sha256': file_sha256(model_corpus / 'manifest.json'),
                             'verified_documents': {split: model[split]['documents'] for split in model},
                             'overlaps': overlaps['model_corpus']},
            'tokenizer_fit_corpus': {'path': fit_corpus.name,
                                     'manifest_sha256': file_sha256(fit_corpus / 'manifest.json'),
                                     'verified_documents': {split: fit[split]['documents'] for split in fit},
                                     'overlaps': overlaps['tokenizer_fit_corpus']},
        },
        'normalization': 'corpus.fingerprint (casefold and whitespace collapse)',
        'status': 'passed' if not any(value for corpus in overlaps.values() for value in corpus.values())
                  else 'exact_overlap_found',
        'limitations': 'Zero exact overlap does not exclude paraphrase, related source passages, or broader source-family leakage. No document text or fingerprints are included.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--model-corpus', type=Path, required=True)
    parser.add_argument('--fit-corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.probe, args.model_corpus, args.fit_corpus)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'status': report['status'],
                      'diagnostic_documents': report['diagnostic_documents'],
                      'overlaps': {name: value['overlaps'] for name, value in report['compared_corpora'].items()}},
                     ensure_ascii=False, indent=2))
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
