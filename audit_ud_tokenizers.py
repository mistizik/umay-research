#!/usr/bin/env python3
"""Compare fixed tokenizer candidates on a pinned, morphology-annotated UD split."""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
TOKENIZER_DIR = ROOT / 'data/tokenizer-repro-20261207'
SENTENCEPIECE_MODEL = ROOT / 'data/sentencepiece-unigram-repro-20261207/first.model'
TREEBANK = ROOT / 'data/quarantine-ud-turkish-boun-09521f40/tr_boun-ud-dev.conllu'
CORPORA = (ROOT / 'data/corpus-20261206T192736Z', ROOT / 'data/corpus-20261206T094310Z')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(text):
    return hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()


def parse_conllu(path):
    sentence = None
    for line in Path(path).read_text(encoding='utf-8').splitlines() + ['']:
        if not line:
            if sentence and sentence['text'] and sentence['words']:
                yield sentence
            sentence = None
        elif line.startswith('# text = '):
            if sentence is None:
                sentence = {'text': '', 'words': []}
            sentence['text'] = line[9:]
        elif not line.startswith('#'):
            if sentence is None:
                sentence = {'text': '', 'words': []}
            fields = line.split('\t')
            if len(fields) == 10 and fields[0].isdigit():
                features = {} if fields[5] == '_' else dict(item.split('=', 1) for item in fields[5].split('|'))
                sentence['words'].append((fields[1], fields[3], len(features)))


def corpus_fingerprints(paths):
    found = defaultdict(set)
    for corpus in paths:
        if not corpus.exists():
            continue
        for split in ('train', 'validation', 'test'):
            file = corpus / f'{split}.jsonl'
            if file.exists():
                with file.open(encoding='utf-8') as stream:
                    for line in stream:
                        found[corpus.name + ':' + split].add(fingerprint(json.loads(line)['text']))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'reports').resolve()):
        raise ValueError('Output must stay under reports/')
    if args.output.exists():
        raise FileExistsError(args.output)

    rows = list(parse_conllu(TREEBANK))
    assert rows and all(row['text'] and row['words'] for row in rows)
    corpus_hashes = corpus_fingerprints(CORPORA)
    evaluation_hashes = {fingerprint(row['text']) for row in rows}
    overlap = {name: len(evaluation_hashes & texts) for name, texts in corpus_hashes.items()}
    assert sum(overlap.values()) == 0, f'exact evaluation/training overlap: {overlap}'

    hf = {name: Tokenizer.from_file(str(TOKENIZER_DIR / f'{name}.json')) for name in ('bpe', 'wordpiece', 'unigram')}
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(SENTENCEPIECE_MODEL))
    candidates = {**hf, 'sentencepiece_unigram': sp}
    assert {name: (obj.get_vocab_size() if name != 'sentencepiece_unigram' else obj.get_piece_size())
            for name, obj in candidates.items()} == {name: 8000 for name in candidates}

    results = {}
    for name, tokenizer in candidates.items():
        is_sp = name == 'sentencepiece_unigram'
        total_bytes = total_tokens = roundtrip_failures = unknown = 0
        by_features = defaultdict(lambda: {'words': 0, 'pieces': 0, 'split_words': 0})
        by_upos = defaultdict(lambda: {'words': 0, 'pieces': 0, 'split_words': 0})
        for row in rows:
            text = row['text']
            if is_sp:
                ids = tokenizer.encode(text, out_type=int)
                decoded = tokenizer.decode(ids)
                unknown += sum(i == tokenizer.unk_id() for i in ids)
            else:
                enc = tokenizer.encode(text, add_special_tokens=False)
                ids = enc.ids
                decoded = tokenizer.decode(ids, skip_special_tokens=False)
                unknown += sum(tok == '[UNK]' and text[start:end] != '[UNK]'
                               for tok, (start, end) in zip(enc.tokens, enc.offsets))
            total_bytes += len(text.encode('utf-8'))
            total_tokens += len(ids)
            roundtrip_failures += decoded != text
            for form, upos, feature_count in row['words']:
                pieces = tokenizer.encode(form, out_type=int) if is_sp else tokenizer.encode(form, add_special_tokens=False).ids
                bucket = str(feature_count) if feature_count < 3 else '3+'
                for group in (by_features[bucket], by_upos[upos]):
                    group['words'] += 1
                    group['pieces'] += len(pieces)
                    group['split_words'] += len(pieces) > 1
        summarize = lambda groups: {key: {**value,
            'pieces_per_word': value['pieces'] / value['words'],
            'split_word_fraction': value['split_words'] / value['words']} for key, value in sorted(groups.items())}
        results[name] = {
            'vocab_size': 8000,
            'tokenizer_sha256': sha256(TOKENIZER_DIR / f'{name}.json') if not is_sp else sha256(SENTENCEPIECE_MODEL),
            'sentence_tokens_per_utf8_byte': total_tokens / total_bytes,
            'sentence_tokens': total_tokens,
            'sentence_utf8_bytes': total_bytes,
            'sentence_roundtrip_failures': roundtrip_failures,
            'unknown_tokens': unknown,
            'morph_feature_buckets': summarize(by_features),
            'upos': summarize(by_upos),
        }
    report = {
        'purpose': 'Exploratory tokenizer efficiency/roundtrip diagnostic on held-out UD Turkish BOUN development text; no tokenizer selection or training approval.',
        'source': {
            'repository': 'UniversalDependencies/UD_Turkish-BOUN',
            'source_url': 'https://github.com/UniversalDependencies/UD_Turkish-BOUN',
            'commit': '09521f40c90904df85524b8e0b43afba6e4c7823',
            'license_claim': 'CC BY-SA 4.0',
            'split': 'dev only; test split not downloaded or evaluated',
            'file': TREEBANK.relative_to(ROOT).as_posix(),
            'sha256': sha256(TREEBANK),
            'sentences': len(rows),
            'ud_words': sum(len(row['words']) for row in rows),
            'utf8_bytes': sum(len(row['text'].encode('utf-8')) for row in rows),
        },
        'candidate_data': {
            'tokenizer_files': {name: sha256(path) for name, path in
                [(n, TOKENIZER_DIR / f'{n}.json') for n in ('bpe', 'wordpiece', 'unigram')]},
            'sentencepiece_model_sha256': sha256(SENTENCEPIECE_MODEL),
            'hf_fit_report_sha256': sha256(TOKENIZER_DIR / 'sonuclar.json'),
            'sentencepiece_fit_report_sha256': sha256(ROOT / 'reports/sentencepiece-unigram-seeded-repro-20261207.json'),
            'exact_normalized_sentence_overlap_with_corpus_splits': overlap,
        },
        'audit_script_sha256': sha256(Path(__file__)),
        'versions': {'tokenizers': __import__('tokenizers').__version__, 'sentencepiece': spm.__version__},
        'method': 'Count sentence-level tokens and exact decode on the identical # text strings. Separately encode numeric-ID UD word forms (multiword-token range rows excluded) and group piece counts by UD morphological feature count and UPOS. This measures orthographic segmentation, not morpheme boundary accuracy or language-model quality.',
        'results': results,
        'limitations': [
            'Only the development split was used; test remains held out.',
            'The corpus carries a CC BY-SA 4.0 claim. It was used only for local evaluation; no raw text is committed or used for Umay training.',
            'This small annotated domain is not representative of modern chat, accounting, legal documents, or general Turkish.',
            'Morphological feature counts are not gold morpheme segmentations.',
            'Tokenizer fitting data has unresolved upstream rights and privacy; these results do not clear it.',
            'Compression and roundtrip do not measure downstream model quality.'
        ]
    }
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'sentences': len(rows), 'overlap': overlap,
                      'scores': {k: {'tokens_per_byte': v['sentence_tokens_per_utf8_byte'],
                                     'roundtrip_failures': v['sentence_roundtrip_failures'],
                                     'unknown_tokens': v['unknown_tokens']} for k, v in results.items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
