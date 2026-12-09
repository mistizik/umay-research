#!/usr/bin/env python3
"""Compare pinned tokenizer pipelines on a deterministic held-out MOT sample."""
import argparse, hashlib, json, random, tarfile, unicodedata
from collections import defaultdict
from pathlib import Path, PurePosixPath

from tokenizers import Tokenizer
from corpus import fingerprint

ROOT = Path(__file__).resolve().parent
ARCHIVES = {
    'eng_voanews.tgz': 'en',
    'tur_voaturkce.tgz': 'tr',
    'tur_amerikaninsesi.tgz': 'tr',
}
SAMPLE_MODULUS = 32


def article_hash(text):
    normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def selected(filename, modulus=SAMPLE_MODULUS):
    value = int.from_bytes(hashlib.sha256(filename.encode('utf-8')).digest()[:8], 'big')
    return value % modulus == 0


def load_sample(archive_dir, modulus=SAMPLE_MODULUS):
    """Load 1/modulus of stable filenames, preferring the current Turkish VOA site."""
    seen, rows = set(), []
    order = ('eng_voanews.tgz', 'tur_voaturkce.tgz', 'tur_amerikaninsesi.tgz')
    for name in order:
        language = ARCHIVES[name]
        with tarfile.open(archive_dir / name, 'r:gz') as source:
            for member in source:
                path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk():
                    raise ValueError(f'unsafe archive member: {member.name}')
                if not member.isfile() or '/article/' not in member.name:
                    continue
                filename = path.name
                if not selected(filename, modulus):
                    continue
                record = json.load(source.extractfile(member))
                if record.get('site_language') != ('eng' if language == 'en' else 'tur'):
                    raise ValueError(f'site language mismatch: {member.name}')
                if record.get('predicted_language') != ('eng' if language == 'en' else 'tur'):
                    raise ValueError(f'predicted language mismatch: {member.name}')
                paragraphs = record.get('paragraphs') or []
                body = '\n'.join(part for part in paragraphs if isinstance(part, str)).strip()
                title = record.get('title') or ''
                if len(body) < 500 or not title:
                    continue
                text = title + '\n\n' + body
                key = language + ':' + article_hash(text)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({'text': text, 'language': language,
                             'body_bytes': len(body.encode('utf-8')),
                             'published_year': str(record.get('time_published') or '')[:4],
                             'source': name})
    return rows


def bootstrap_difference(rows, candidate_counts, baseline_counts, iterations=2000, seed=42):
    if not rows or iterations < 1:
        raise ValueError('rows and iterations required')
    byte_counts = [len(row['text'].encode('utf-8')) for row in rows]
    def metric(indices):
        return sum(candidate_counts[i] - baseline_counts[i] for i in indices) / sum(byte_counts[i] for i in indices)
    full = list(range(len(rows)))
    rng = random.Random(seed)
    samples = sorted(metric([rng.randrange(len(rows)) for _ in rows]) for _ in range(iterations))
    return {'difference_tokens_per_byte': metric(full),
            'bootstrap_95_interval': [samples[int((iterations - 1) * .025)],
                                      samples[int((iterations - 1) * .975)]],
            'iterations': iterations, 'seed': seed}


def evaluate(tokenizer, rows, sentencepiece=False):
    totals = defaultdict(lambda: {'documents': 0, 'bytes': 0, 'tokens': 0,
                                  'unknown_tokens': 0, 'roundtrip_failures': 0})
    counts = defaultdict(list)
    for row in rows:
        text = row['text']
        if sentencepiece:
            ids = tokenizer.encode(text, out_type=int)
            unknown = sum(token_id == tokenizer.unk_id() for token_id in ids)
            decoded = tokenizer.decode(ids)
        else:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            ids = encoded.ids
            unknown = sum(token == '[UNK]' and text[start:end] != '[UNK]'
                          for token, (start, end) in zip(encoded.tokens, encoded.offsets))
            decoded = tokenizer.decode(ids, skip_special_tokens=False)
        nbytes = len(text.encode('utf-8'))
        counts[row['language']].append(len(ids))
        item = totals[row['language']]
        item['documents'] += 1
        item['bytes'] += nbytes
        item['tokens'] += len(ids)
        item['unknown_tokens'] += unknown
        item['roundtrip_failures'] += decoded != text
    groups = {lang: {**value, 'tokens_per_byte': value['tokens'] / value['bytes']}
              for lang, value in totals.items()}
    return groups, counts


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, default=ROOT / 'data/quarantine-mot-v1.11/releases')
    parser.add_argument('--corpus', type=Path, default=ROOT / 'data/corpus-20261206T094310Z')
    parser.add_argument('--tokenizers', type=Path, default=ROOT / 'data/tokenizer-repro-20261208-sentinel')
    parser.add_argument('--fit-report', type=Path, help='defaults to sonuclar.json in --tokenizers')
    parser.add_argument('--sentencepiece-model', type=Path, default=ROOT / 'data/sentencepiece-unigram-repro-20261207/first.model')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.fit_report is None:
        args.fit_report = args.tokenizers / 'sonuclar.json'
    return args


def main():
    args = parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'reports').resolve()):
        raise ValueError('output must stay under reports/')
    if args.output.exists():
        raise FileExistsError(args.output)

    fit_report_path = args.fit_report
    spm_report_path = ROOT / 'reports/sentencepiece-unigram-seeded-repro-20261207.json'
    fit_report = json.loads(fit_report_path.read_text(encoding='utf-8'))
    spm_report = json.loads(spm_report_path.read_text(encoding='utf-8'))
    manifest = json.loads((args.corpus / 'manifest.json').read_text(encoding='utf-8'))
    fit_splits = {split: sha256(args.corpus / f'{split}.jsonl')
                  for split in ('train', 'validation', 'test')}
    if any(fit_splits[split] != manifest['files_sha256'][f'{split}.jsonl']
           for split in ('train', 'validation', 'test')):
        raise RuntimeError('fit corpus files do not match their manifest')
    if (fit_report['metadata']['train_sha256'] != fit_splits['train'] or
            fit_report['metadata']['eval_sha256'] != fit_splits['validation'] or
            spm_report['train_jsonl_sha256'] != fit_splits['train'] or
            spm_report['validation_sha256'] != fit_splits['validation']):
        raise RuntimeError('tokenizer candidates were not fit against this corpus revision')

    rows = load_sample(args.archives)
    fit_rows = []
    for split in ('train', 'validation', 'test'):
        with (args.corpus / f'{split}.jsonl').open(encoding='utf-8') as stream:
            fit_rows.extend(json.loads(line)['text'] for line in stream)
    fit_fingerprints = {fingerprint(text) for text in fit_rows}
    overlap = sum(fingerprint(row['text']) in fit_fingerprints for row in rows)
    if overlap:
        raise RuntimeError(f'{overlap} exact sampled-text overlaps with tokenizer-fit corpus')

    hf_results, count_vectors = {}, {}
    for name in ('bpe', 'wordpiece', 'unigram'):
        path = args.tokenizers / f'{name}.json'
        if fit_report[name]['tokenizer_sha256'] != sha256(path):
            raise RuntimeError(f'{name} artifact does not match its fit report')
        tokenizer = Tokenizer.from_file(str(path))
        if tokenizer.get_vocab_size(with_added_tokens=True) != 8000:
            raise ValueError(f'{name} vocabulary size is not 8,000')
        groups, vectors = evaluate(tokenizer, rows)
        hf_results[name] = {'tokenizer_sha256': sha256(path), 'groups': groups}
        count_vectors[name] = vectors

    import sentencepiece as spm
    sp_path = args.sentencepiece_model
    if (spm_report['models']['first']['model_sha256'] != sha256(sp_path) or
            not spm_report['same_piece_ids_and_scores'] or not spm_report['same_canonical_model']):
        raise RuntimeError('SentencePiece model does not match its repeated-fit report')
    sp_tokenizer = spm.SentencePieceProcessor(model_file=str(sp_path))
    if sp_tokenizer.get_piece_size() != 8000:
        raise ValueError('SentencePiece vocabulary size is not 8,000')
    groups, vectors = evaluate(sp_tokenizer, rows, sentencepiece=True)
    hf_results['sentencepiece_unigram'] = {'tokenizer_sha256': sha256(sp_path), 'groups': groups}
    count_vectors['sentencepiece_unigram'] = vectors

    bootstrap = {}
    for name in hf_results:
        if name == 'bpe':
            continue
        bootstrap[name] = {}
        for language in ('tr', 'en'):
            lang_rows = [row for row in rows if row['language'] == language]
            bootstrap[name][language] = bootstrap_difference(
                lang_rows, count_vectors[name][language], count_vectors['bpe'][language])

    report = {
        'purpose': 'external-source token compression and lossless roundtrip diagnostic; not tokenizer selection or model quality',
        'sample': {'source': 'MOT v1.11 VOA articles', 'hash_rule': 'SHA256(article filename) first 8 bytes modulo 32 == 0',
                   'minimum_body_characters': 500, 'documents_after_exact_dedup': len(rows),
                   'language_documents': {lang: sum(row['language'] == lang for row in rows) for lang in ('tr', 'en')},
                   'languages_verified_against_source_metadata': True,
                   'source_priority_for_duplicate_Turkish_articles': ['tur_voaturkce.tgz', 'tur_amerikaninsesi.tgz'],
                   'exact_overlap_with_tokenizer_fit_corpus': overlap,
                   'fit_corpus_split_sha256': fit_splits,
                   'year_range': [min(row['published_year'] for row in rows), max(row['published_year'] for row in rows)]},
        'archive_sha256': {name: sha256(args.archives / name) for name in ARCHIVES},
        'provenance': {'benchmark_script_sha256': sha256(__file__),
                       'tokenizer_fit_report_sha256': sha256(fit_report_path),
                       'sentencepiece_reproducibility_report_sha256': sha256(spm_report_path)},
        'vocabulary_size': 8000,
        'tokenizers': hf_results,
        'paired_document_bootstrap_candidate_minus_bpe': bootstrap,
        'versions': {'python': __import__('platform').python_version(),
                     'tokenizers': __import__('tokenizers').__version__,
                     'sentencepiece': spm.__version__},
        'limitations': ['Filename-hash sampling is reproducible but not a random, human-reviewed sample.',
                        'MOT is a single-source news corpus; these token counts do not indicate Turkish fluency or model quality.',
                        'Exact deduplication does not remove near duplicates, translations, or benchmark contamination.',
                        'The four tokenizer pipelines use different normalization and pre-tokenization; this is not an algorithm-only ablation.',
                        'No training-data, privacy, legal, or publication approval is implied.']}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'documents': report['sample']['language_documents'],
                      'exact_fit_overlap': overlap,
                      'tokens_per_byte': {name: {lang: values['tokens_per_byte'] for lang, values in result['groups'].items()}
                                          for name, result in hf_results.items()},
                      'bootstrap': bootstrap}, ensure_ascii=False))


if __name__ == '__main__':
    main()
