import hashlib, json


def load_diagnostic(path, corpus_manifest):
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf8'))
    probe = path/'probe.jsonl'
    digest = hashlib.sha256(probe.read_bytes()).hexdigest()
    if manifest.get('status') != 'complete' or digest != manifest.get('probe_sha256'):
        raise ValueError('Incomplete or altered diagnostic')
    for split in ('train', 'validation'):
        if manifest.get(split+'_sha256') != corpus_manifest['files_sha256'][split+'.jsonl']:
            raise ValueError('Diagnostic was checked against a different corpus')
    with probe.open(encoding='utf8') as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != manifest['selected'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Diagnostic row count or IDs invalid')
    return rows, digest
