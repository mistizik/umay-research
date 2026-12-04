#!/usr/bin/env python3
"""Conservative metadata triage: labels are review priorities, not legal clearance."""
import csv, json, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCHMARK = re.compile(r'(^|[/_\-.])(benchmark|eval|evaluation|leaderboard|test|mmlu|belebele|flores|xnli|cetvel|turkbench|truthful|truthfulqa|yks[0-9]{0,4})([/_\-.]|$)', re.I)
RESTRICTED = re.compile(r'(^|[-,])(nc|nd)([-,]|$)|non.?commercial', re.I)
UNKNOWN = {'', 'unknown', 'other', 'cc', 'not-for-all-audiences'}

def classify(row):
    tags = row.get('tags', '').split('|')
    languages = [t[9:] for t in tags if t.startswith('language:')]
    modalities = row.get('modalities', '').split(',')
    licenses = row.get('licenses', '').lower().split(',')
    name = row['id'].lower()
    gated = str(row.get('gated', '')).lower() not in ('false', '', 'none')
    benchmark = bool(BENCHMARK.search(name) or any('benchmark' in t or 'leaderboard' in t for t in tags))
    uncertain_license = any(x in UNKNOWN for x in licenses)
    restricted = any(RESTRICTED.search(x) for x in licenses)
    nontext = 'text' not in modalities
    flags = []
    if gated: flags.append('gated')
    if benchmark: flags.append('possible_benchmark')
    if restricted: flags.append('restricted_license')
    if uncertain_license: flags.append('license_unknown')
    if nontext: flags.append('text_modality_not_tagged')
    if len(languages) > 2: flags.append('multilingual_filter_required')
    # shortcut: metadata tags and names miss relevant datasets and benchmarks; review cards and content before training.
    status = 'hold' if flags and any(x in flags for x in ('gated', 'possible_benchmark', 'restricted_license', 'license_unknown')) else ('review' if nontext else 'candidate')
    preferred = any(x in row.get('tasks','') for x in ('text-generation','translation','summarization','question-answering'))
    score = (20 if status == 'candidate' else 0) + (8 if languages == ['tr'] else 0) + (4 if len(languages) <= 2 else 0) + (3 if preferred else 0)
    return {'status':status, 'score':score, 'flags':'|'.join(flags), 'languages':','.join(languages)}

def main():
    with (ROOT/'data/envanter.csv').open(encoding='utf-8', newline='') as f: rows = list(csv.DictReader(f))
    assert rows and len({r['id'] for r in rows}) == len(rows)
    for row in rows: row.update(classify(row))
    rows.sort(key=lambda r: (-r['score'], -int(r.get('downloads') or 0), r['id']))
    with (ROOT/'data/adaylar.csv').open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    counts=Counter(r['status'] for r in rows)
    flags=Counter(f for r in rows for f in r['flags'].split('|') if f)
    report={'total':len(rows), 'status':dict(counts), 'flags':dict(flags),
        'definition':'Only metadata triage; all candidate licenses and content require review. Flags overlap.',
        'top_20':[{'id':r['id'],'license_tags':r['licenses'],'flags':r['flags']} for r in rows[:20]]}
    (ROOT/'data/aday-ozeti.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__': main()
