#!/usr/bin/env python3
"""Create a Turkish dataset inventory and a small, source-traceable pilot."""
import csv, json, re, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)

def request(url):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'AnadoluDilResearch/0.1'})
            with urllib.request.urlopen(req, timeout=45) as response:
                return json.load(response), response.headers
        except Exception:
            if attempt == 3: raise
            time.sleep(2 ** attempt)

def inventory():
    url = 'https://huggingface.co/api/datasets?filter=language%3Atr&limit=100'
    records = []
    while url:
        items, headers = request(url)
        for item in items:
            tags = item.get('tags', [])
            records.append({'id': item['id'], 'revision': item.get('sha', ''),
                'licenses': ','.join(x[8:] for x in tags if x.startswith('license:')),
                'modalities': ','.join(x[9:] for x in tags if x.startswith('modality:')),
                'tasks': ','.join(x[16:] for x in tags if x.startswith('task_categories:')),
                'gated': item.get('gated', False), 'downloads': item.get('downloads', 0),
                'tags': '|'.join(tags)})
        link = headers.get('Link', '')
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
        print(f'Envanter: {len(records)}', flush=True)
    with (DATA / 'envanter.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    print(f'Tamamlandı: {len(records)} veri kümesi')

def pilot():
    # shortcut: Wikipedia-only pilot is not representative; add diverse licensed sources before conclusions.
    sources = [('tr', '20231101.tr'), ('en', '20231101.en')]
    output = DATA / 'pilot.jsonl'
    rows = []
    for language, config in sources:
        for offset in (0, 100, 200, 300, 400):
            query = urllib.parse.urlencode({'dataset':'wikimedia/wikipedia', 'config':config, 'split':'train', 'offset':offset, 'length':100})
            payload, _ = request('https://datasets-server.huggingface.co/rows?' + query)
            for entry in payload['rows']:
                row = entry['row']
                text = row.get('text', '')
                if isinstance(text, str) and text.strip():
                    rows.append({'language':language, 'dataset':'wikimedia/wikipedia', 'config':config,
                        'split':'train', 'row_idx':entry['row_idx'], 'id':row.get('id'), 'url':row.get('url'),
                        'license':'cc-by-sa-3.0 AND GFDL (dataset metadata; verify source terms)', 'text':text})
            print(f'{language}: {offset + 100} satır istendi', flush=True)
    with output.open('w', encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{len(rows)} kayıt: {output}')

if __name__ == '__main__':
    import sys
    {'inventory': inventory, 'pilot': pilot}[sys.argv[1]]()
