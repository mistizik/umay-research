#!/usr/bin/env python3
"""Prepare the pinned BOUN development split as a local LM diagnostic."""
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data/quarantine-ud-turkish-boun-09521f40/tr_boun-ud-dev.conllu'
SOURCE_SHA256 = 'b3531bb26337b3ef258796e6948d2c3469e71704613b9373cd87f341409e2d8d'
MODEL_CORPUS = ROOT / 'data/corpus-20261206T192736Z'
REVISION = '09521f40c90904df85524b8e0b43afba6e4c7823'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sentences(path):
    current = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines() + ['']:
        if not line:
            if current.get('id') and current.get('text'):
                yield current
            current = {}
        elif line.startswith('# sent_id = '):
            current['id'] = line[12:]
        elif line.startswith('# text = '):
            current['text'] = line[9:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError('BOUN dev file does not match the pinned SHA-256')
    if args.output.exists():
        raise FileExistsError(args.output)
    corpus_manifest = json.loads((MODEL_CORPUS / 'manifest.json').read_text(encoding='utf-8'))
    rows = list(sentences(SOURCE))
    if len(rows) != 979 or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Unexpected BOUN dev sentence count or duplicate IDs')
    args.output.mkdir(parents=True)
    probe = args.output / 'probe.jsonl'
    with probe.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps({'id': row['id'], 'language': 'tr', 'kind': 'ud_boun_dev', 'text': row['text']}, ensure_ascii=False) + '\n')
    manifest = {
        'status': 'complete', 'dataset': 'UniversalDependencies/UD_Turkish-BOUN',
        'revision': REVISION, 'license_claim': 'CC BY-SA 4.0', 'split': 'dev',
        'source_sha256': SOURCE_SHA256, 'selected': len(rows),
        'train_sha256': corpus_manifest['files_sha256']['train.jsonl'],
        'validation_sha256': corpus_manifest['files_sha256']['validation.jsonl'],
        'probe_sha256': sha256(probe),
        'note': 'Local diagnostic only. The held-out test split was not downloaded or used.'
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'sentences': len(rows), 'probe_sha256': manifest['probe_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
