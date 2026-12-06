#!/usr/bin/env python3
"""Expand the Turkish inventory with public dataset-card metadata, not training approval."""
import collections, datetime, json, re, time, urllib.request
from pathlib import Path
from corpus import DATA, guarded_write, MAX_RESPONSE
from triage import classify


def analyze(item):
    tags=item.get('tags',[]) or []
    descriptions=item.get('description') or ''
    card=item.get('cardData') or {}
    if not isinstance(card,dict): card={}
    licenses=card.get('license',[])
    if not isinstance(licenses,list): licenses=[licenses]
    source=card.get('source_datasets',[])
    if not isinstance(source,list): source=[source]
    source=[str(x) for x in source if x]
    source += [t[16:] for t in tags if t.startswith('source_datasets:')]
    row={'id':item['id'],'revision':item.get('sha',''),
         'licenses':','.join(str(x) for x in licenses if x) or ','.join(t[8:] for t in tags if t.startswith('license:')),
         'modalities':','.join(t[9:] for t in tags if t.startswith('modality:')),
         'tasks':','.join(t[16:] for t in tags if t.startswith('task_categories:')),
         'tags':'|'.join(tags),'gated':item.get('gated',False),'description':descriptions[:1500],
         'declared_sources':sorted(set(source))}
    row.update(classify(row))
    signals=[]
    if not descriptions.strip(): signals.append('no_description')
    if re.search(r'personal data|kişisel veri|medical|patient|hasta|court|mahkeme|legal|hukuk',descriptions,re.I): signals.append('sensitive_content_review')
    if re.search(r'benchmark|evaluation dataset|leaderboard|test set',descriptions,re.I): signals.append('possible_evaluation_in_description')
    if re.search(r'synthetic|sentetik|generated|üretilmiş',descriptions,re.I): signals.append('synthetic_or_generated_claim')
    if source: signals.append('declared_upstream_sources')
    row['card_signals']=signals
    return refine_tag_signals(row)


def refine_tag_signals(row):
    tags={tag.lower() for tag in row.get('tags','').split('|')}
    signals=row['card_signals']
    if tags & {'synthetic','machine-translation','language_creators:machine-generated'} and 'synthetic_or_generated_claim' not in signals:
        signals.append('synthetic_or_generated_claim')
    if tags & {'legal','legislation','regulations','court','medical','health','patient'} and 'sensitive_content_review' not in signals:
        signals.append('sensitive_content_review')
    if tags & {'ocr','text-extraction','qwen-vl'} and 'extraction_or_ocr_claim' not in signals:
        signals.append('extraction_or_ocr_claim')
    return apply_signals(row)


def apply_signals(row):
    signals=row['card_signals']
    original_status=row['status']
    if 'possible_evaluation_in_description' in signals: row['status']='hold'
    elif row['status']=='candidate' and any(s in signals for s in ('sensitive_content_review','no_description')): row['status']='review'
    if original_status == 'candidate' and row['status'] != 'candidate': row['score'] -= 20
    return row


def audit():
    DATA.mkdir(exist_ok=True)
    name='kart-denetimi-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.jsonl'
    dest=DATA/name; url='https://huggingface.co/api/datasets?filter=language%3Atr&limit=100&full=true'
    counts=collections.Counter(); count=0
    while url:
        for attempt in range(8):
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'MistizikResearch/0.3'})
                with urllib.request.urlopen(req,timeout=45) as response:
                    body=response.read(MAX_RESPONSE+1); link=response.headers.get('Link','')
                if len(body)>MAX_RESPONSE: raise ValueError('response exceeds safety limit')
                items=json.loads(body); break
            except OSError as exc:
                if getattr(exc,'code',None) not in (None,429,500,502,503,504) or attempt==7: raise
                delay=60 if getattr(exc,'code',None)==429 else min(30,2**attempt)
                if hasattr(exc,'close'): exc.close()
                print(f'Waiting {delay}s before retry',flush=True); time.sleep(delay)
        for item in items:
            row=analyze(item); guarded_write(dest,json.dumps(row,ensure_ascii=False)+'\n',root=DATA)
            counts[row['status']]+=1; counts.update(row['card_signals']); count+=1
        print('Cards inspected:',count,flush=True)
        match=re.search(r'<([^>]+)>;\s*rel="next"',link); url=match.group(1) if match else None
    result={'observed_datasets':count,'signals_overlap':True,'counts':dict(counts),'file':name,
            'limitation':'Automated metadata and truncated descriptions; not a content, privacy, provenance, or license clearance.'}
    guarded_write(DATA/(name+'.summary.json'),json.dumps(result,ensure_ascii=False,indent=2)+'\n',root=DATA)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': audit()
