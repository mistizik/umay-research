#!/usr/bin/env python3
"""Auditable tokenizer-corpus collection with a free-space reserve. Does not train any model."""
import argparse, datetime, hashlib, json, re, shutil, time, unicodedata, urllib.parse, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
MIN_FREE = 5_000_000_000
MAX_RESPONSE = 20_000_000
MAX_TEXT = 512
SOURCES = [
    {'id':'wikimedia/wikipedia','config':'20231101.tr','lang':'tr','kind':'encyclopedia','license':'cc-by-sa-3.0 / gfdl (dataset tags; source terms vary)'},
    {'id':'wikimedia/wikipedia','config':'20231101.en','lang':'en','kind':'encyclopedia','license':'cc-by-sa-3.0 / gfdl (dataset tags; source terms vary)'},
    {'id':'moganai/turkish-synthetic-documents','config':'default','lang':'tr','kind':'synthetic_documents','license':'cc-by-4.0 (dataset card)'},
    {'id':'3nesdeniz/turkish-daily-dialogues-5k','config':'default','lang':'tr','kind':'synthetic_dialogue','license':'cc-by-4.0 (dataset card)','source_splits':True},
]


def disk_usage(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and not p.is_symlink())


def guarded_write(path, content, root=DATA, limit=None, min_free=MIN_FREE):
    payload = content.encode('utf-8')
    if (limit is not None and disk_usage(root) + len(payload) > limit) or shutil.disk_usage(root).free - len(payload) < min_free:
        raise RuntimeError('Storage cap or free-space reserve reached')
    with path.open('ab') as file:
        file.write(payload)


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent':'MistizikResearch/0.3'})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                body = response.read(MAX_RESPONSE + 1)
            if len(body) > MAX_RESPONSE: raise ValueError('response size exceeded')
            return json.loads(body)
        except (OSError, TimeoutError) as exc:
            code = getattr(exc, 'code', None)
            if code not in (None, 429, 500, 502, 503, 504) or attempt == 7: raise
            if code == 429:
                header = exc.headers.get('Retry-After', '') if exc.headers else ''
                delay = min(60, max(10, int(header))) if header.isdigit() else 60
                print(f'Rate limited; waiting {delay}s before retry', flush=True)
            else: delay = min(30, 2 ** attempt)
            if hasattr(exc, 'close'): exc.close()
            time.sleep(delay)


def revision(name):
    return fetch('https://huggingface.co/api/datasets/' + name)['sha']


def page_offsets(total, pages):
    if total <= 0: return []
    count = min(pages, (total + 49) // 50)
    if count == 1: return [0]
    return [i * max(0, total - 50) // (count - 1) for i in range(count)]


def cached_page(spec, section, offset, sha):
    key = json.dumps(['offset-v2',spec['id'],spec['config'],section,offset,sha],ensure_ascii=False)
    name = hashlib.sha256(key.encode()).hexdigest()+'.json'
    directory = DATA / 'cache'; directory.mkdir(exist_ok=True)
    path=directory/name
    if path.exists():
        with path.open(encoding='utf-8') as f: return json.load(f)
    params={'dataset':spec['id'],'config':spec['config'],'split':section,'offset':offset,'length':50}
    response=fetch('https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode(params))
    rows=[]
    for entry in response.get('rows',[]):
        row=entry['row']
        rows.append({'row_idx':entry['row_idx'], 'row':{k:row[k] for k in ('id','text','url','conversation_id','messages','source','topic') if k in row}})
    payload={'rows':rows}
    guarded_write(path,json.dumps(payload,ensure_ascii=False)+'\n',root=DATA)
    return payload


def clean_with_offset(text):
    if not isinstance(text, str): return '', 0
    text = unicodedata.normalize('NFC', text.replace('\x00', '')).strip()
    if len(text) < 80: return '', 0
    offset = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big') % (max(0, len(text)-MAX_TEXT)+1)
    text = text[offset:offset+MAX_TEXT]
    if sum(c.isprintable() or c in '\n\r\t' for c in text) / len(text) < .98: return '', 0
    return text, offset


def clean(text):
    return clean_with_offset(text)[0]


_EMAIL_LOCAL_CHARS = frozenset('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._%+-')
_EMAIL_DOMAIN = re.compile(r'[A-Za-z0-9.-]+\.[A-Za-z]{2,}')


def _has_email(text):
    at = text.find('@')
    while at >= 0:
        left = at - 1
        while left >= 0 and text[left] in _EMAIL_LOCAL_CHARS:
            left -= 1
        if left < at - 1 and _EMAIL_DOMAIN.match(text, at + 1):
            return True
        at = text.find('@', at + 1)
    return False


def privacy_flags(text):
    flags = []
    if _has_email(text): flags.append('email')
    if re.search(r"(?<!\d)(?:\+90[\s-]*)?0?5\d{2}[\s()-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)", text): flags.append('tr_mobile')
    if re.search(r"(?i)(?:t\.?\s*c\.?\s*(?:kimlik(?:\s*(?:no|numarası|numarasi))?|no)|kimlik\s*(?:no|numarası|numarasi))\s*[:#.-]?\s*\d{11}(?!\d)", text): flags.append('tr_identity_label')
    if re.search(r"(?i)\b(?:vkn|vergi\s*(?:no|numarası|numarasi))\s*[:#.-]?\s*\d{10}(?!\d)", text): flags.append('tax_id_label')
    return tuple(flags)


def privacy_flag(text):
    flags = privacy_flags(text)
    return flags[0] if flags else None


def fingerprint(text):
    return hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()


def simhash(text):
    words = re.findall(r"\w+", text.casefold())
    if len(words) < 8: return None
    shingles = {' '.join(words[i:i+3]) for i in range(len(words)-2)}
    vector=[0]*64
    for shingle in shingles:
        v=int.from_bytes(hashlib.blake2b(shingle.encode(),digest_size=8).digest(),'big')
        for bit in range(64): vector[bit] += 1 if (v >> bit) & 1 else -1
    return sum((1 << bit) for bit, weight in enumerate(vector) if weight >= 0)


def word_shingles(text):
    words = re.findall(r'\w+', text.casefold())
    return {' '.join(words[i:i+5]) for i in range(len(words)-4)}


def near_shingle_match(shingles, index, previous):
    if len(shingles) < 10: return False
    candidates = {i for shingle in shingles for i in index.get(shingle, ())}
    return any(len(shingles & previous[i]) / len(shingles | previous[i]) >= .7 for i in candidates)


def split_key(doc_id):
    n = int(hashlib.sha256(doc_id.encode()).hexdigest()[:8],16) % 100
    return 'test' if n < 10 else ('validation' if n < 20 else 'train')


def make_run(pages, mix='equal'):
    if not 1 <= pages <= 20: raise ValueError('pages must be between 1 and 20')
    if mix not in ('equal', 'wiki50'): raise ValueError('unknown source mix')
    DATA.mkdir(exist_ok=True)
    run = DATA / ('corpus-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    run.mkdir()
    records = []
    report = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'limit_bytes':None, 'minimum_free_bytes':MIN_FREE, 'pages_per_source':pages, 'source_mix':mix,
              'sources':[], 'failures':[], 'status':'running', 'limitations':[
                  'Dataset Viewer rows are not revision-pinned; recorded Hub SHA is observational only.',
                  'Evenly spaced pages and deterministic 512-character windows are sampled; not representative. External benchmark contamination not checked.',
                  'Exact duplicates, close SimHash and 5-word shingle Jaccard >= 0.7 matches (minimum 10 shingles) removed; other near duplicates may remain. First accepted record wins.',
                  'Email, Turkish-mobile, labelled identity and tax-number patterns are screened in all selected windows; this is not comprehensive personal-data detection.',
                  'Source licenses, rights and personal-data claims require further review before model publication.']}
    seen = set()
    bands = defaultdict(list)
    shingle_index, previous_shingles = defaultdict(list), []
    duplicates = Counter()
    privacy_skipped = Counter()
    size_cache = {}
    try:
        for spec in SOURCES:
            src = dict(spec)
            try:
                src['sha_before'] = revision(spec['id'])
                src['accepted'] = 0
                if spec['id'] not in size_cache:
                    query = urllib.parse.urlencode({'dataset':spec['id']})
                    entries = fetch('https://datasets-server.huggingface.co/size?' + query)['size']['splits']
                    size_cache[spec['id']] = {(r['config'],r['split']):r['num_rows'] for r in entries}
                sections = ('train','validation','test') if spec.get('source_splits') else ('train',)
                src['source_rows'] = {section:size_cache[spec['id']][(spec['config'],section)] for section in sections}
                source_pages = [(section, offset) for section in sections for offset in page_offsets(src['source_rows'][section], min(pages,10) if section in ('validation','test') else pages)]
                for section, offset in source_pages:
                    payload = cached_page(spec,section,offset,src['sha_before'])
                    if not payload.get('rows'): continue
                    for entry in payload['rows']:
                        row = entry['row']
                        rawtext = row.get('text')
                        if spec.get('source_splits'):
                            rawtext = '\n'.join(m.get('content','') for m in row.get('messages',[]) if isinstance(m,dict) and isinstance(m.get('content'),str))
                        text, crop_start = clean_with_offset(rawtext)
                        if not text: continue
                        flag = privacy_flag(text)
                        if flag:
                            privacy_skipped[flag] += 1; continue
                        digest = fingerprint(text)
                        if digest in seen:
                            duplicates['exact'] += 1; continue
                        signature = simhash(text)
                        possible = set()
                        if signature is not None:
                            for band in range(4): possible.update(bands[(band,(signature >> (band*16)) & 65535)])
                        if any((signature ^ other).bit_count() <= 3 and .8 <= len(text) / length <= 1.25 for other,length in possible):
                            duplicates['near_simhash'] += 1; continue
                        shingles = word_shingles(text)
                        if near_shingle_match(shingles, shingle_index, previous_shingles):
                            duplicates['near_shingles'] += 1; continue
                        seen.add(digest)
                        if len(shingles) >= 10:
                            for shingle in shingles: shingle_index[shingle].append(len(previous_shingles))
                            previous_shingles.append(shingles)
                        if signature is not None:
                            for band in range(4): bands[(band,(signature >> (band*16)) & 65535)].append((signature,len(text)))
                        identifier = str(row.get('id') or row.get('conversation_id') or entry['row_idx'])
                        records.append({'dataset':spec['id'], 'config':spec['config'], 'split_source':section,
                          'row_idx':entry['row_idx'], 'id':identifier, 'source_url':row.get('url'),
                          'original_characters':len(rawtext), 'truncated':len(rawtext) > MAX_TEXT,
                          'crop_start_normalized':crop_start,
                          'source_group': [row.get('topic'), row.get('source',{}).get('scenario_family')] if spec.get('source_splits') else None,
                          'language':spec['lang'], 'kind':spec['kind'], 'license':spec['license'],
                          'split_rule':'source_split' if spec.get('source_splits') else 'document_hash',
                          'split':section if spec.get('source_splits') else split_key(spec['id'] + ':' + spec['config'] + ':' + identifier),
                          'sha256_normalized':digest, 'text':text})
                        src['accepted'] += 1
                    print(f"{spec['lang']} {spec['kind']} {section}: offset {offset}, accepted {src['accepted']}", flush=True)
                src['sha_after'] = revision(spec['id'])
                if src['sha_before'] != src['sha_after']: raise RuntimeError('Dataset revision changed during collection')
            except Exception as exc:
                report['failures'].append({'source':spec['id'], 'config':spec['config'], 'error':str(exc)})
            report['sources'].append(src)
        # Do not use partial snapshots if any source could not be checked.
        if report['failures']: raise RuntimeError('Source retrieval incomplete; corpus not released')
        # Balance bytes separately for each split: 4 parts Turkish and 1 part English.
        groups=defaultdict(list)
        for r in records: groups[(r['split'],r['language'])].append(r)
        selected=[]
        for split in ('train','validation','test'):
            tr=groups[(split,'tr')]; en=groups[(split,'en')]
            wiki=[r for r in tr if r['kind']=='encyclopedia']
            documents=[r for r in tr if r['kind']=='synthetic_documents']
            dialogue=[r for r in tr if r['kind']=='synthetic_dialogue']
            if not wiki or not documents or not dialogue or not en: raise RuntimeError(f'Missing required source in {split}')
            total=lambda xs: sum(len(r['text'].encode()) for r in xs)
            if mix == 'equal':
                tr_each=min(total(wiki), total(documents), total(dialogue), 4*total(en)/3)
                targets=(tr_each, tr_each, tr_each, 3*tr_each/4)
            else:
                weights=(.5, .2, .3)
                tr_total=min(*(total(items)/weight for items,weight in zip((wiki,documents,dialogue),weights)), 4*total(en))
                targets=tuple(tr_total*weight for weight in weights) + (tr_total/4,)
            for items, target in zip((wiki,documents,dialogue,en), targets):
                count=0
                # shortcut: greedy whole-document packing is approximate; upgrade for larger or more varied corpora.
                ordered = sorted(items, key=lambda r: hashlib.sha256((r['dataset']+':'+r['config']+':'+r['id']).encode()).digest())
                for record in ordered:
                    size=len(record['text'].encode())
                    if count + size <= target:
                        selected.append(record); count+=size
                if not count: raise RuntimeError(f'No balanced source documents in {split}')
        for record in selected:
            guarded_write(run/(record['split']+'.jsonl'), json.dumps(record,ensure_ascii=False)+'\n', root=DATA)
        totals=defaultdict(lambda: Counter())
        for r in selected:
            totals[r['split']][r['language']+'_documents'] += 1
            totals[r['split']][r['language']+'_bytes'] += len(r['text'].encode())
            totals[r['split']][r['language']+'_'+r['kind']+'_documents'] += 1
        report['totals']={k:dict(v) for k,v in totals.items()}
        report['files_sha256'] = {}
        for split in ('train','validation','test'):
            file = run/(split+'.jsonl')
            with file.open('rb') as f: report['files_sha256'][file.name] = hashlib.file_digest(f,'sha256').hexdigest()
        report['privacy_screening_skips']=dict(privacy_skipped)
        report['duplicates_removed']=dict(duplicates)
        report['downloaded_unique_documents']=len(records)
        report['selected_documents']=len(selected)
        report['status']='complete'
    except Exception as exc:
        report['status']='incomplete'; report['error']=str(exc)
    try:
        guarded_write(run/'manifest.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n', root=DATA)
    except Exception as exc:
        report['status']='incomplete'; report['error']='Could not write manifest: ' + str(exc)
        print(report['error'], flush=True)
    print(json.dumps(report,ensure_ascii=False,indent=2), flush=True)
    if report['status'] != 'complete': raise SystemExit(1)
    return run

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--pages',type=int,default=10)
    parser.add_argument('--mix', choices=('equal','wiki50'), default='equal')
    args=parser.parse_args(); make_run(args.pages, args.mix)
