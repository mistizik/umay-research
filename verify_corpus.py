#!/usr/bin/env python3
"""Check corpus provenance, split isolation, measured balance, and manifest totals."""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
from corpus import fingerprint, split_key


def verify(path):
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete': raise ValueError('incomplete corpus')
    seen, documents, groups, report = set(), set(), {}, {}
    for split in ('train','validation','test'):
        counts=Counter()
        file=path/(split+'.jsonl')
        with file.open('rb') as binary:
            expected_hash=manifest.get('files_sha256',{}).get(file.name)
            if expected_hash is None: raise ValueError(f'missing file hash in manifest: {file.name}')
            if hashlib.file_digest(binary,'sha256').hexdigest() != expected_hash: raise ValueError(f'file hash mismatch: {file.name}')
        with file.open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line); sha=fingerprint(r['text'])
                if sha != r['sha256_normalized'] or sha in seen: raise ValueError('duplicate or corrupted text')
                expected = r['split_source'] if r.get('split_rule') == 'source_split' else split_key(r['dataset']+':'+r['config']+':'+r['id'])
                if r['split'] != split or expected != split: raise ValueError('wrong split')
                if not r['license'] or not r['dataset'] or not r['config']: raise ValueError('missing provenance')
                key=(r['dataset'],r['config'],r['id'])
                if key in documents: raise ValueError('document repeated across splits')
                documents.add(key); seen.add(sha)
                group=r.get('source_group')
                if group and all(value is not None for value in group):
                    group_key=(r['dataset'], *group)
                    if group_key in groups and groups[group_key] != split: raise ValueError('source group crosses splits')
                    groups[group_key]=split
                counts[r['language']+'_documents']+=1
                counts[r['language']+'_bytes']+=len(r['text'].encode())
                counts[r['language']+'_'+r['kind']+'_documents']+=1
        if dict(counts) != manifest['totals'][split]: raise ValueError('manifest mismatch')
        total=counts['tr_bytes']+counts['en_bytes']
        if not total or not .75 <= counts['tr_bytes']/total <= .85: raise ValueError('language balance outside tolerance')
        if min(counts['en_documents'],counts['tr_encyclopedia_documents'],counts['tr_synthetic_documents_documents'],counts['tr_synthetic_dialogue_documents']) < 1: raise ValueError('missing source')
        report[split]={'documents':counts['tr_documents']+counts['en_documents'], 'turkish_byte_share':round(counts['tr_bytes']/total,4), 'counts':dict(counts)}
    if len(seen) != manifest['selected_documents']: raise ValueError('document count mismatch')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('corpus', type=Path)
    print(json.dumps(verify(p.parse_args().corpus),ensure_ascii=False,indent=2))
