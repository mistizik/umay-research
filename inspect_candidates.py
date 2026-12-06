#!/usr/bin/env python3
"""Inspect dataset schemas and up to ten examples without saving the raw examples."""
import argparse, collections, datetime, hashlib, json, re, threading, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from corpus import DATA, MAX_RESPONSE, guarded_write, privacy_flag


def fetch(url):
    req=urllib.request.Request(url,headers={'User-Agent':'MistizikResearch/0.3'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req,timeout=8) as response:
                body=response.read(MAX_RESPONSE+1)
            if len(body)>MAX_RESPONSE: raise ValueError('response size exceeded')
            return json.loads(body)
        except OSError as exc:
            code=getattr(exc,'code',None)
            if code not in (None,500,502,503,504) or attempt == 2:
                if hasattr(exc,'close'): exc.close()
                raise
            if hasattr(exc,'close'): exc.close()
            time.sleep(2**attempt)


def text_fields(value):
    if isinstance(value,str): return [value]
    if isinstance(value,list): return [text for item in value for text in text_fields(item)]
    if isinstance(value,dict): return [text for key,item in value.items() if key.lower() not in ('url','id','role','license','source','image','audio') for text in text_fields(item)]
    return []


def inspect(row):
    name=row['id']; info={'id':name,'inventory_revision':row['revision'],'license_tags':row['licenses'],
                          'status':'not_approved','viewer_revision_pinned':False,
                          'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    hub_url='https://huggingface.co/api/datasets/'+urllib.parse.quote(name,safe='/')
    info['hub_sha_before']=fetch(hub_url)['sha']
    query=urllib.parse.urlencode({'dataset':name})
    splits=fetch('https://datasets-server.huggingface.co/splits?'+query).get('splits',[])
    trains=[x for x in splits if x['split']=='train']
    train=next((x for x in trains if re.search(r'(^|[._/-])(?:tr|tur_latn)$',x['config'],re.I)),None)
    selected='explicit_turkish_config' if train else 'first_train_unverified_language'
    if train is None: train=next(iter(trains),None)
    if not train: info['error']='No visible train split'; return info
    query=urllib.parse.urlencode({'dataset':name,'config':train['config'],'split':'train'})
    page=fetch('https://datasets-server.huggingface.co/first-rows?'+query)
    info['hub_sha_after']=fetch(hub_url)['sha']
    if info['hub_sha_before'] != info['hub_sha_after']: raise RuntimeError('Dataset revision changed during preview')
    examples=page.get('rows',[])[:10]
    fields=[f['name'] for f in page.get('features',[])]
    chunks=[x for r in examples for x in text_fields(r.get('row',{})) if len(x.strip()) >= 40]
    info.update(config=train['config'], config_selection=selected, fields=fields, sampled_rows=len(examples),
       text_fields_40plus=len(chunks), characters=sum(len(x) for x in chunks),
       privacy_pattern_hits=sum(bool(privacy_flag(x)) for x in chunks),
       turkish_character_hits=sum(bool(re.search('[çğıöşüÇĞİÖŞÜ]',x)) for x in chunks))
    return info


def inspect_safe(row, rate_limit):
    if rate_limit.is_set(): return None
    try: return inspect(row)
    except Exception as exc:
        status=getattr(exc,'code',None)
        if status==429: rate_limit.set()
        result={'id':row['id'],'inventory_revision':row['revision'],'status':'not_approved',
                'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'error':str(exc)}
        if status==429:
            result['http_status']=429
            result['retry_after']=exc.headers.get('Retry-After','') if getattr(exc,'headers',None) else ''
        if hasattr(exc,'close'): exc.close()
        return result


def run(path,limit,retry_errors=True):
    if not 1 <= limit <= 2000: raise ValueError('limit must be 1..2000')
    candidates=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['status']=='candidate': candidates.append(row)
    candidates.sort(key=lambda r:(-r['score'],r['id']))
    with path.open('rb') as f: audit_sha=hashlib.file_digest(f,'sha256').hexdigest()
    # A new format records source revisions and the exact input audit snapshot.
    dest=DATA/'icerik-onizleme-v3.jsonl'; latest={}
    if dest.exists():
        with dest.open(encoding='utf-8') as f:
            for line in f:
                result=json.loads(line)
                if result.get('audit_sha256') == audit_sha: latest[result['id']]=result
    pending=[row for row in candidates[:limit] if row['id'] not in latest or (retry_errors and 'error' in latest[row['id']])]
    rate_limit=threading.Event()
    pool=ThreadPoolExecutor(max_workers=2)
    try:
        for result in pool.map(lambda row: inspect_safe(row,rate_limit),pending):
            if result is None: continue
            result['audit_sha256']=audit_sha
            guarded_write(dest,json.dumps(result,ensure_ascii=False)+'\n',root=DATA)
            latest[result['id']]=result
            print(result['id'], 'unavailable' if 'error' in result else f"{result['sampled_rows']} rows", flush=True)
            if result.get('http_status')==429: break
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    stats=collections.Counter()
    for r in latest.values():
        stats['datasets']+=1;stats['errors']+=bool(r.get('error'));stats['text_found']+=r.get('text_fields_40plus',0)>0;stats['pattern_hits']+=r.get('privacy_pattern_hits',0)>0
    stats['rate_limited']=rate_limit.is_set()
    print(json.dumps(dict(stats),ensure_ascii=False),flush=True)
    return rate_limit.is_set()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('audit',type=Path);p.add_argument('--limit',type=int,default=40)
    p.add_argument('--skip-errors',action='store_true',help='Only inspect candidates without a previous attempt')
    args=p.parse_args()
    if run(args.audit,args.limit,retry_errors=not args.skip_errors): raise SystemExit(2)
