#!/usr/bin/env python3
"""Run a tiny synthetic QLoRA fit probe for one pinned pretrained model."""
import argparse, hashlib, json, time, traceback
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--revision',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--length',type=int,default=128)
    a=p.parse_args()
    if a.length < 8: raise ValueError('length must be at least 8')
    if not torch.cuda.is_available(): raise SystemExit('CUDA is unavailable')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    free,total=torch.cuda.mem_get_info();started=time.perf_counter()
    result={'purpose':'synthetic one-step QLoRA hardware fit probe; not model quality or Umay training',
            'model':a.model,'revision':a.revision,'sequence_length':a.length,
            'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':total,'gpu_free_before_bytes':free,
            'torch':str(torch.__version__),'transformers':__import__('transformers').__version__,
            'peft':__import__('peft').__version__,'bitsandbytes':__import__('bitsandbytes').__version__}
    try:
        tokenizer=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
        model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,device_map={'':0},low_cpu_mem_usage=True)
        model.config.use_cache=False
        model=prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model=get_peft_model(model,LoraConfig(r=4,lora_alpha=8,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
        trainable=[x for x in model.parameters() if x.requires_grad]
        before=[x.detach().clone() for x in trainable]
        ids=tokenizer(('Türkçe belge: tarih 06.12.2026, tutar 120,50 TL. ' * (a.length+20)),
                      return_tensors='pt',truncation=True,max_length=a.length)['input_ids'].to('cuda:0')
        optimizer=torch.optim.AdamW(trainable,lr=1e-4);model.train();optimizer.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,labels=ids).loss
        if not torch.isfinite(loss).item(): raise RuntimeError('non-finite loss')
        loss.backward();optimizer.step();torch.cuda.synchronize()
        changed=any(not torch.equal(x,y) for x,y in zip(before,trainable))
        if not changed: raise RuntimeError('adapter weights did not change')
        result.update(status='passed',loss=float(loss.detach()),trainable_parameters=sum(x.numel() for x in trainable),
                      adapter_weights_changed=changed)
    except Exception as e:
        result.update(status='failed',error_type=type(e).__name__,error=str(e)[:2000],traceback=traceback.format_exc()[-5000:])
    finally:
        torch.cuda.synchronize()
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=round(time.perf_counter()-started,2))
        a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['status']!='passed': raise SystemExit(1)


if __name__=='__main__': main()
