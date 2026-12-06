#!/usr/bin/env python3
"""Create a bounded local Wikisource diagnostic, not a final independent test."""
import argparse, datetime, hashlib, json, urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from corpus import DATA, cached_page, clean_with_offset, fetch, fingerprint, guarded_write, page_offsets, privacy_flag, revision, word_shingles
from verify_corpus import verify

SOURCE = {'id': 'wikimedia/wikisource', 'config': '20231201.tr'}


def index_text(text, index, shingles_list, hashes):
    shingles = word_shingles(text)
    hashes.add(fingerprint(text))
    if len(shingles) >= 10:
        for shingle in shingles: index[shingle].append(len(shingles_list))
        shingles_list.append(shingles)


def overlaps(text, index, shingles_list, hashes):
    if fingerprint(text) in hashes: return True
    shingles = word_shingles(text)
    if len(shingles) < 10: return True
    candidates = {i for shingle in shingles for i in index.get(shingle, ())}
    return any(len(shingles & shingles_list[i])/len(shingles | shingles_list[i]) >= .7 for i in candidates)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--pages', type=int, default=10, choices=range(1, 21))
    args = p.parse_args()
    verify(args.corpus)
    DATA.mkdir(exist_ok=True)
    run = DATA / ('wikisource-diagnostic-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    run.mkdir()
    index, shingles_list, hashes = defaultdict(list), [], set()
    for split in ('train', 'validation'):
        with (args.corpus/(split+'.jsonl')).open(encoding='utf8') as f:
            for line in f: index_text(json.loads(line)['text'], index, shingles_list, hashes)
    before = revision(SOURCE['id'])
    query = urllib.parse.urlencode({'dataset': SOURCE['id']})
    sizes = fetch('https://datasets-server.huggingface.co/size?' + query)['size']['splits']
    total = next(s['num_rows'] for s in sizes if s['config']==SOURCE['config'] and s['split']=='train')
    selected, skipped = [], Counter()
    for offset in page_offsets(total, args.pages):
        entries = cached_page(SOURCE, 'train', offset, before).get('rows', [])
        if len(entries) != min(50, total-offset): raise RuntimeError('Incomplete source page; diagnostic not released')
        for entry in entries:
            row = entry['row']
            text, crop = clean_with_offset(row.get('text'))
            if not text: skipped['short_or_invalid'] += 1; continue
            if privacy_flag(text): skipped['privacy_pattern'] += 1; continue
            if overlaps(text, index, shingles_list, hashes): skipped['duplicate_overlap_or_short_shingles'] += 1; continue
            index_text(text, index, shingles_list, hashes)
            selected.append({'id': 'wikisource-row-' + str(entry['row_idx']), 'dataset': SOURCE['id'],
                             'config': SOURCE['config'], 'source_id': str(row.get('id')), 'row_idx': entry['row_idx'],
                             'source_url': row.get('url'), 'crop_start_normalized': crop,
                             'language': 'tr', 'kind': 'wikisource', 'text': text})
        print('offset', offset, 'selected', len(selected), flush=True)
    after = revision(SOURCE['id'])
    if after != before or not selected: raise RuntimeError('Source changed or no usable rows; diagnostic not released')
    output = run/'probe.jsonl'
    guarded_write(output, ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected), root=DATA)
    corpus_manifest=json.loads((args.corpus/'manifest.json').read_text(encoding='utf8'))
    report = {'status': 'complete', 'dataset': SOURCE['id'], 'config': SOURCE['config'], 'pages': args.pages,
              'source_rows': total, 'hub_sha_before': before, 'hub_sha_after': after,
              'train_sha256': corpus_manifest['files_sha256']['train.jsonl'],
              'validation_sha256': corpus_manifest['files_sha256']['validation.jsonl'],
              'probe_sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'selected': len(selected),
              'skipped': dict(skipped), 'limitations': ['Viewer rows are not revision-pinned.',
              'Systematic page and 512-character window sampling is not representative.',
              'Exact and 5-word Jaccard >= 0.7 checks against train, validation and earlier selected windows do not catch all overlap.',
              'Privacy pattern screening is incomplete; caches retain raw rows.',
              'Source rights and attribution require review; diagnostic not approved for publication or training.']}
    guarded_write(run/'manifest.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n',root=DATA)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
