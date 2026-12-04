#!/usr/bin/env python3
"""Download a small local review sample; not approved training data."""
import csv, json, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = [('moganai/turkishfineweb2-cleaned','default'), ('moganai/turkish-synthetic-documents','default')]
LIMIT = 20_000_000

def sample():
    with (ROOT/'data/envanter.csv').open(encoding='utf-8', newline='') as f:
        inventory={r['id']:r for r in csv.DictReader(f)}
    output=ROOT/'data'/('kaynak-ornekleri-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.jsonl')
    # shortcut: viewer rows may reflect newer revisions; resolve/pin exact revision before training or publication.
    with output.open('x', encoding='utf-8') as f:
        size=0
        for dataset, config in SOURCES:
            query=urllib.parse.urlencode({'dataset':dataset,'config':config,'split':'train','offset':0,'length':10})
            req=urllib.request.Request('https://datasets-server.huggingface.co/rows?'+query,headers={'User-Agent':'MistizikResearch/0.1'})
            try:
                try:
                    with urllib.request.urlopen(req,timeout=45) as res:
                        raw=res.read(LIMIT+1)
                except urllib.error.HTTPError as exc:
                    if exc.code != 422: raise
                    exc.close()
                    preview=urllib.parse.urlencode({'dataset':dataset,'config':config,'split':'train'})
                    req=urllib.request.Request('https://datasets-server.huggingface.co/first-rows?'+preview,headers={'User-Agent':'MistizikResearch/0.1'})
                    with urllib.request.urlopen(req,timeout=45) as res:
                        raw=res.read(LIMIT+1)
                if len(raw)>LIMIT: raise ValueError('Response exceeds sample byte limit')
                data=json.loads(raw)
                count=0
                for entry in data['rows'][:10]:
                    row=entry['row']; text=row.get('text')
                    if not isinstance(text,str) or not text.strip(): continue
                    record={'dataset':dataset,'config':config,'split':'train','row_idx':entry['row_idx'],
                        'inventory_revision_unverified':inventory.get(dataset,{}).get('revision'),
                        'license_metadata':inventory.get(dataset,{}).get('licenses'),
                        'source_url':row.get('url'), 'text':text}
                    line=json.dumps(record,ensure_ascii=False)+'\n'; size+=len(line.encode('utf-8'))
                    if size>LIMIT: raise ValueError('Output exceeds sample byte limit')
                    f.write(line); count+=1
                print(f'{dataset}: {count} text rows')
            except Exception as exc:
                print(f'{dataset}: FAILED {type(exc).__name__}: {exc}')

if __name__=='__main__': sample()
