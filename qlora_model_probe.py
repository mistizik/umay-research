#!/usr/bin/env python3
"""Run a tiny synthetic QLoRA fit probe for one pinned pretrained model."""
import argparse, hashlib, json, subprocess, threading, time, traceback
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def monitor_gpu_memory(stop, samples):
    while not stop.is_set():
        try:
            used, total = subprocess.check_output(
                ['nvidia-smi', '--id=0', '--query-gpu=memory.used,memory.total',
                 '--format=csv,noheader,nounits'], text=True, stderr=subprocess.DEVNULL, timeout=2
            ).strip().split(',')
            used, total = int(used.strip()), int(total.strip())
            samples['peak_used_mib'] = max(samples['peak_used_mib'], used)
            samples['total_mib'] = total
            samples['count'] += 1
        except Exception as e:
            samples['error'] = f'{type(e).__name__}: {e}'[:500]
        stop.wait(0.25)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--revision',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--length',type=int,default=128)
    a=p.parse_args()
    if a.length < 8: raise ValueError('length must be at least 8')
    if a.output.exists(): raise FileExistsError(a.output)
    if not torch.cuda.is_available(): raise SystemExit('CUDA is unavailable')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.cuda.init();torch.cuda.reset_peak_memory_stats(0)
    free,total=torch.cuda.mem_get_info();started=time.perf_counter()
    result={'purpose':'synthetic one-step QLoRA hardware fit probe; not model quality or Umay training',
            'model':a.model,'revision':a.revision,'sequence_length':a.length,
            'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':total,'gpu_free_before_bytes':free,
            'torch':str(torch.__version__),'transformers':__import__('transformers').__version__,
            'peft':__import__('peft').__version__,'bitsandbytes':__import__('bitsandbytes').__version__}
    samples={'peak_used_mib':0,'total_mib':None,'count':0,'error':None}
    stop=threading.Event();monitor=threading.Thread(target=monitor_gpu_memory,args=(stop,samples),daemon=True)
    monitor.start()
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
        stop.set();monitor.join()
        try: torch.cuda.synchronize(0)
        except Exception as e: result['cuda_sync_error']=f'{type(e).__name__}: {e}'[:500]
        try:
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
        except Exception as e: result['cuda_memory_stats_error']=f'{type(e).__name__}: {e}'[:500]
        result.update(nvidia_smi_peak_used_mib=samples['peak_used_mib'],
                      nvidia_smi_total_mib=samples['total_mib'],nvidia_smi_sample_count=samples['count'],
                      nvidia_smi_error=samples['error'],seconds=round(time.perf_counter()-started,2))
        with a.output.open('x',encoding='utf8') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['status']!='passed': raise SystemExit(1)


if __name__=='__main__': main()
